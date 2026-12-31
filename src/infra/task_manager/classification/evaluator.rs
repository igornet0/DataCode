//! Side-effect-free evaluator for `complexity(...)` annotations.
//!
//! Dynamic complexity expressions are evaluated before the main callable runs.
//! The evaluator is intentionally tiny: constants, parameters, arithmetic,
//! comparisons, `len()`, `min/max/abs/int/float/round/sqrt` and conditionals.
//! Evaluation is bounded by depth/node limits and any error falls back to the
//! default complexity instead of failing the runtime.

use super::complexity::Complexity;
use crate::common::numeric::IntValue;
use crate::common::value::Value;
use crate::lexer::TokenKind;
use crate::parser::ast::{Arg, BinaryOpKind, Expr};

/// Limits for evaluating a complexity expression (prevents runaway evaluation).
#[derive(Debug, Clone, Copy)]
pub struct EvalLimits {
    pub max_depth: usize,
    pub max_nodes: usize,
}

impl Default for EvalLimits {
    fn default() -> Self {
        Self {
            max_depth: 64,
            max_nodes: 1024,
        }
    }
}

/// Static complexity annotation, if no parameters are referenced.
pub fn is_static_expression(expr: &Expr, param_names: &[String]) -> bool {
    !expr_uses_any_param(expr, param_names)
}

fn expr_uses_any_param(expr: &Expr, param_names: &[String]) -> bool {
    match expr {
        Expr::Variable { name, .. } => param_names.iter().any(|p| p == name),
        Expr::Binary { left, right, .. } => {
            expr_uses_any_param(left, param_names) || expr_uses_any_param(right, param_names)
        }
        Expr::Unary { right, .. } => expr_uses_any_param(right, param_names),
        Expr::Call { args, .. } => args.iter().any(|a| match a {
            Arg::Positional(e) => expr_uses_any_param(e, param_names),
            _ => true,
        }),
        Expr::If {
            condition,
            then_branch,
            else_branch,
            ..
        } => {
            expr_uses_any_param(condition, param_names)
                || branch_uses_any_param(then_branch, param_names)
                || branch_uses_any_param(else_branch, param_names)
        }
        Expr::Literal { .. } => false,
        _ => true,
    }
}

fn branch_uses_any_param(branch: &crate::parser::ast::IfBranch, params: &[String]) -> bool {
    match branch {
        crate::parser::ast::IfBranch::Expr(e) => expr_uses_any_param(e, params),
        crate::parser::ast::IfBranch::Block(_) => true,
    }
}

/// Evaluate a complexity annotation against call arguments.
///
/// Never panics and never mutates arguments. Any evaluation error (unknown
/// function, division by zero, unsupported expression, too deep, non-finite)
/// yields [`Complexity::DEFAULT`].
pub fn evaluate_complexity(
    annotation: Option<&Expr>,
    param_names: &[String],
    args: &[Value],
) -> Complexity {
    evaluate_complexity_with_limits(annotation, param_names, args, EvalLimits::default())
}

/// Same as [`evaluate_complexity`] with explicit evaluation limits.
pub fn evaluate_complexity_with_limits(
    annotation: Option<&Expr>,
    param_names: &[String],
    args: &[Value],
    limits: EvalLimits,
) -> Complexity {
    let Some(expr) = annotation else {
        return Complexity::DEFAULT;
    };
    let mut ctx = EvalContext {
        params: param_names,
        args,
        limits,
        nodes: 0,
    };
    match ctx.eval(expr, 0) {
        Ok(v) if v.is_finite() => Complexity::from_f64(v),
        _ => Complexity::DEFAULT,
    }
}

/// Evaluate an expression to a plain f64 (also useful for tests/introspection).
pub fn evaluate_expression(
    expr: &Expr,
    param_names: &[String],
    args: &[Value],
) -> Result<f64, String> {
    let mut ctx = EvalContext {
        params: param_names,
        args,
        limits: EvalLimits::default(),
        nodes: 0,
    };
    let v = ctx.eval(expr, 0)?;
    if v.is_finite() {
        Ok(v)
    } else {
        Err("non-finite complexity".to_string())
    }
}

struct EvalContext<'a> {
    params: &'a [String],
    args: &'a [Value],
    limits: EvalLimits,
    nodes: usize,
}

impl<'a> EvalContext<'a> {
    fn eval(&mut self, expr: &Expr, depth: usize) -> Result<f64, String> {
        if depth > self.limits.max_depth {
            return Err("complexity expression too deep".to_string());
        }
        self.nodes += 1;
        if self.nodes > self.limits.max_nodes {
            return Err("complexity expression too large".to_string());
        }
        match expr {
            Expr::Literal { value, .. } => value_to_f64(value),
            Expr::Variable { name, .. } => self.param_value(name),
            Expr::Unary { op, right, .. } => {
                let v = self.eval(right, depth + 1)?;
                match op {
                    TokenKind::Minus => Ok(-v),
                    TokenKind::Plus => Ok(v),
                    TokenKind::Bang => Ok(if v == 0.0 { 1.0 } else { 0.0 }),
                    _ => Err("unsupported unary op".to_string()),
                }
            }
            Expr::Binary {
                left, op, right, ..
            } => {
                let l = self.eval(left, depth + 1)?;
                let r = self.eval(right, depth + 1)?;
                match op {
                    BinaryOpKind::Builtin(tok) => match tok {
                        TokenKind::Plus => Ok(l + r),
                        TokenKind::Minus => Ok(l - r),
                        TokenKind::Star => Ok(l * r),
                        TokenKind::StarStar => Ok(l.powf(r)),
                        TokenKind::Slash => {
                            if r == 0.0 {
                                Err("division by zero".to_string())
                            } else {
                                Ok(l / r)
                            }
                        }
                        TokenKind::SlashSlash => {
                            if r == 0.0 {
                                Err("division by zero".to_string())
                            } else {
                                Ok((l / r).floor())
                            }
                        }
                        TokenKind::Percent => {
                            if r == 0.0 {
                                Err("division by zero".to_string())
                            } else {
                                Ok(l % r)
                            }
                        }
                        TokenKind::Less => Ok(bool_to_f64(l < r)),
                        TokenKind::LessEqual => Ok(bool_to_f64(l <= r)),
                        TokenKind::Greater => Ok(bool_to_f64(l > r)),
                        TokenKind::GreaterEqual => Ok(bool_to_f64(l >= r)),
                        TokenKind::EqualEqual => Ok(bool_to_f64((l - r).abs() < f64::EPSILON)),
                        TokenKind::BangEqual => Ok(bool_to_f64((l - r).abs() >= f64::EPSILON)),
                        TokenKind::And => Ok(bool_to_f64(l != 0.0 && r != 0.0)),
                        TokenKind::Or => Ok(bool_to_f64(l != 0.0 || r != 0.0)),
                        _ => Err("unsupported binary op".to_string()),
                    },
                    BinaryOpKind::Plugin { .. } => {
                        Err("plugin operators are not allowed".to_string())
                    }
                }
            }
            Expr::Call { name, args, .. } => {
                let mut vals = Vec::with_capacity(args.len());
                for arg in args {
                    match arg {
                        Arg::Positional(e) => vals.push(self.eval(e, depth + 1)?),
                        _ => return Err("named/spread args are not allowed".to_string()),
                    }
                }
                eval_builtin_call(name, &vals)
            }
            Expr::If {
                condition,
                then_branch,
                else_branch,
                ..
            } => {
                let c = self.eval(condition, depth + 1)?;
                let branch = if c != 0.0 { then_branch } else { else_branch };
                match branch {
                    crate::parser::ast::IfBranch::Expr(e) => self.eval(e, depth + 1),
                    crate::parser::ast::IfBranch::Block(_) => {
                        Err("block expressions are not allowed".to_string())
                    }
                }
            }
            _ => Err("unsupported complexity expression".to_string()),
        }
    }

    fn param_value(&self, name: &str) -> Result<f64, String> {
        let Some(idx) = self.params.iter().position(|p| p == name) else {
            return Err(format!("unknown variable '{}'", name));
        };
        let Some(value) = self.args.get(idx) else {
            return Err(format!("missing argument '{}'", name));
        };
        value_to_f64(value)
    }
}

fn bool_to_f64(b: bool) -> f64 {
    if b {
        1.0
    } else {
        0.0
    }
}

fn value_to_f64(v: &Value) -> Result<f64, String> {
    match v {
        Value::Number(n) => Ok(*n),
        Value::Int(IntValue::Finite(n)) => Ok(*n as f64),
        Value::Int(IntValue::PosInfinity) => Err("non-finite int".to_string()),
        Value::Int(IntValue::NegInfinity) => Err("non-finite int".to_string()),
        Value::Float(crate::common::numeric::FloatValue::Finite(n)) => Ok(*n),
        Value::Bool(b) => Ok(bool_to_f64(*b)),
        Value::String(s) => Ok(s.chars().count() as f64),
        Value::Array(a) => Ok(a.borrow().len() as f64),
        Value::Tuple(t) => Ok(t.borrow().len() as f64),
        Value::Table(t) => Ok(t.borrow().len() as f64),
        Value::ByteBuffer(b) => Ok(b.len as f64),
        Value::Object(o) => Ok(o.borrow().len() as f64),
        Value::Set(s) => Ok(s.borrow().len() as f64),
        _ => Err("argument is not numeric".to_string()),
    }
}

fn eval_builtin_call(name: &str, args: &[f64]) -> Result<f64, String> {
    match name {
        "len" => Ok(args.first().copied().unwrap_or(0.0)),
        "abs" => Ok(args.first().copied().unwrap_or(0.0).abs()),
        "int" => Ok(args.first().copied().unwrap_or(0.0).trunc()),
        "float" => Ok(args.first().copied().unwrap_or(0.0)),
        "round" => Ok(args.first().copied().unwrap_or(0.0).round()),
        "sqrt" => Ok(args.first().copied().unwrap_or(0.0).max(0.0).sqrt()),
        "min" => args
            .iter()
            .copied()
            .reduce(f64::min)
            .ok_or_else(|| "min() needs an argument".to_string()),
        "max" => args
            .iter()
            .copied()
            .reduce(f64::max)
            .ok_or_else(|| "max() needs an argument".to_string()),
        "pow" => {
            if args.len() < 2 {
                return Err("pow() needs two arguments".to_string());
            }
            Ok(args[0].powf(args[1]))
        }
        _ => Err(format!("function '{}' is not allowed in complexity", name)),
    }
}

/// Convenience: parse a YAML/JSON-like numeric complexity literal from a string.
pub fn parse_static_complexity(raw: &str) -> Complexity {
    raw.trim()
        .parse::<f64>()
        .map(Complexity::from_f64)
        .unwrap_or(Complexity::DEFAULT)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::numeric::IntValue;
    use crate::lexer::Lexer;
    use crate::parser::Parser;

    fn parse_expr(source: &str) -> Expr {
        let tokens = Lexer::new(source).tokenize().expect("lex");
        let mut parser = Parser::new(tokens);
        parser.parse_single_expression().expect("parse")
    }

    #[test]
    fn static_and_dynamic_evaluation() {
        let expr = parse_expr("len(data) / 1000");
        let params = vec!["data".to_string()];
        let args = vec![Value::String("x".repeat(50_000))];
        let c = evaluate_complexity(Some(&expr), &params, &args);
        assert_eq!(c.value(), 50);
        assert!(!is_static_expression(&expr, &params));
    }

    #[test]
    fn errors_fall_back_to_default() {
        let expr = parse_expr("missing_fn(1)");
        let c = evaluate_complexity(Some(&expr), &[], &[]);
        assert_eq!(c, Complexity::DEFAULT);
        let expr = parse_expr("x / 0");
        let params = vec!["x".to_string()];
        let args = vec![Value::Int(IntValue::Finite(4))];
        assert_eq!(
            evaluate_complexity(Some(&expr), &params, &args),
            Complexity::DEFAULT
        );
    }

    #[test]
    fn clamps_out_of_range() {
        let expr = parse_expr("10000");
        assert_eq!(evaluate_complexity(Some(&expr), &[], &[]).value(), 100);
        let expr = parse_expr("-5");
        assert_eq!(evaluate_complexity(Some(&expr), &[], &[]).value(), 1);
    }
}
