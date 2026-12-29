use crate::common::error::LangError;
use crate::common::numeric::IntValue;
use crate::common::value::Value;
use crate::lexer::TokenKind;
/// Константное сворачивание (constant folding) - вычисление константных выражений во время компиляции
use crate::parser::ast::{BinaryOpKind, Expr, IfBranch};

/// Only finite IEEE pairs participate in arithmetic / ordered-compare folding.
fn finite_ieee_pair(l: &Value, r: &Value) -> Option<(f64, f64)> {
    let x = l.as_ieee_f64()?;
    let y = r.as_ieee_f64()?;
    (x.is_finite() && y.is_finite()).then_some((x, y))
}

fn value_as_bitwise_int(v: &Value) -> Option<i64> {
    match v {
        Value::Int(IntValue::Finite(n)) => Some(*n),
        Value::Number(n) if n.is_finite() && n.fract() == 0.0 => {
            Some(crate::common::numeric::f64_trunc_to_i64_clamped(*n))
        }
        _ => None,
    }
}

fn int_pair(l: &Value, r: &Value) -> Option<(i64, i64)> {
    Some((value_as_bitwise_int(l)?, value_as_bitwise_int(r)?))
}

fn shift_amount(b: i64) -> Option<u32> {
    if b < 0 {
        return None;
    }
    Some((b as u32).min(63))
}

fn int_result(n: i64) -> Value {
    Value::Int(IntValue::Finite(n))
}

fn concat_operand_string(v: &Value) -> Option<String> {
    if let Some(x) = v.as_ieee_f64() {
        if !x.is_finite() {
            return None;
        }
    }
    Some(v.to_string())
}

/// Constant-fold `l + r` when either side is a string, matching runtime `+` concatenation.
pub(crate) fn fold_string_concat(l: &Value, r: &Value) -> Option<Value> {
    if !matches!(l, Value::String(_)) && !matches!(r, Value::String(_)) {
        return None;
    }
    let left = concat_operand_string(l)?;
    let right = concat_operand_string(r)?;
    let mut buf = String::with_capacity(left.len() + right.len());
    buf.push_str(&left);
    buf.push_str(&right);
    Some(Value::String(buf))
}

/// Оптимизация: вычисляет константные выражения во время компиляции
pub fn evaluate_constant_expr(expr: &Expr) -> Result<Option<Value>, LangError> {
    match expr {
        Expr::Literal { value, .. } => Ok(Some(value.clone())),
        Expr::ArrayLiteral { .. } => Ok(None),
        Expr::ObjectLiteral { .. }
        | Expr::DictComprehension { .. }
        | Expr::ListComprehension { .. } => Ok(None),
        Expr::TupleLiteral { .. } => Ok(None),
        Expr::Property { .. } => Ok(None),
        Expr::MethodCall { .. } => Ok(None),
        Expr::InterpolatedString { .. } => Ok(None),
        Expr::Binary {
            left, op, right, ..
        } => {
            let left_val = evaluate_constant_expr(left)?;
            let right_val = evaluate_constant_expr(right)?;

            if let (Some(l), Some(r)) = (left_val, right_val) {
                let op = match op {
                    BinaryOpKind::Builtin(t) => t,
                    BinaryOpKind::Plugin { .. } => return Ok(None),
                };
                match op {
                    TokenKind::Plus => {
                        if let Some((n1, n2)) = finite_ieee_pair(&l, &r) {
                            return Ok(Some(Value::Number(n1 + n2)));
                        }
                        if let Some(v) = fold_string_concat(&l, &r) {
                            return Ok(Some(v));
                        }
                        Ok(None)
                    }
                    TokenKind::Minus => {
                        if let Some((n1, n2)) = finite_ieee_pair(&l, &r) {
                            Ok(Some(Value::Number(n1 - n2)))
                        } else {
                            Ok(None)
                        }
                    }
                    TokenKind::Star => {
                        if let Some((n1, n2)) = finite_ieee_pair(&l, &r) {
                            return Ok(Some(Value::Number(n1 * n2)));
                        }
                        if let Value::String(s) = &l {
                            if let Some(ix) = r.as_finite_f64() {
                                let count = ix as i64;
                                return Ok(Some(if count <= 0 {
                                    Value::String(String::new())
                                } else {
                                    Value::String(s.repeat(count as usize))
                                }));
                            }
                        }
                        if let Value::String(s) = &r {
                            if let Some(ix) = l.as_finite_f64() {
                                let count = ix as i64;
                                return Ok(Some(if count <= 0 {
                                    Value::String(String::new())
                                } else {
                                    Value::String(s.repeat(count as usize))
                                }));
                            }
                        }
                        Ok(None)
                    }
                    TokenKind::Slash => {
                        if let Some((n1, n2)) = finite_ieee_pair(&l, &r) {
                            if n2 == 0.0 {
                                return Ok(None);
                            }
                            Ok(Some(Value::Number(n1 / n2)))
                        } else {
                            Ok(None)
                        }
                    }
                    TokenKind::SlashSlash => {
                        if let Some((n1, n2)) = finite_ieee_pair(&l, &r) {
                            if n2 == 0.0 {
                                return Ok(None);
                            }
                            Ok(Some(Value::Number((n1 / n2).floor())))
                        } else {
                            Ok(None)
                        }
                    }
                    TokenKind::EqualEqual => Ok(Some(Value::Bool(l == r))),
                    TokenKind::BangEqual => Ok(Some(Value::Bool(l != r))),
                    TokenKind::Greater => {
                        Ok(Some(if let Some((n1, n2)) = finite_ieee_pair(&l, &r) {
                            Value::Bool(n1 > n2)
                        } else {
                            return Ok(None);
                        }))
                    }
                    TokenKind::Less => Ok(Some(if let Some((n1, n2)) = finite_ieee_pair(&l, &r) {
                        Value::Bool(n1 < n2)
                    } else {
                        return Ok(None);
                    })),
                    TokenKind::GreaterEqual => {
                        Ok(Some(if let Some((n1, n2)) = finite_ieee_pair(&l, &r) {
                            Value::Bool(n1 >= n2)
                        } else {
                            return Ok(None);
                        }))
                    }
                    TokenKind::LessEqual => {
                        Ok(Some(if let Some((n1, n2)) = finite_ieee_pair(&l, &r) {
                            Value::Bool(n1 <= n2)
                        } else {
                            return Ok(None);
                        }))
                    }
                    TokenKind::Amp => Ok(int_pair(&l, &r).map(|(a, b)| int_result(a & b))),
                    TokenKind::Pipe => Ok(int_pair(&l, &r).map(|(a, b)| int_result(a | b))),
                    TokenKind::Caret => Ok(int_pair(&l, &r).map(|(a, b)| int_result(a ^ b))),
                    TokenKind::LessLess => Ok(int_pair(&l, &r)
                        .and_then(|(a, b)| shift_amount(b).map(|s| int_result(a.wrapping_shl(s))))),
                    TokenKind::GreaterGreater => Ok(int_pair(&l, &r)
                        .and_then(|(a, b)| shift_amount(b).map(|s| int_result(a >> s)))),
                    _ => Ok(None),
                }
            } else {
                Ok(None)
            }
        }
        Expr::Unary { op, right, .. } => {
            let right_val = evaluate_constant_expr(right)?;
            if let Some(r) = right_val {
                match op {
                    TokenKind::Minus => Ok(Some(match r {
                        Value::Int(iv) => Value::Int(-iv),
                        Value::Float(fv) => Value::Float(-fv),
                        _ => return Ok(None),
                    })),
                    TokenKind::Bang => Ok(Some(Value::Bool(!r.is_truthy()))),
                    TokenKind::Tilde => Ok(value_as_bitwise_int(&r).map(|n| int_result(!n))),
                    _ => Ok(None),
                }
            } else {
                Ok(None)
            }
        }
        Expr::If {
            condition,
            then_branch,
            else_branch,
            ..
        } => {
            let cond_val = evaluate_constant_expr(condition)?;
            if let Some(Value::Bool(b)) = cond_val {
                let branch = if b { then_branch } else { else_branch };
                match branch {
                    IfBranch::Expr(e) => evaluate_constant_expr(e),
                    IfBranch::Block(_) => Ok(None),
                }
            } else {
                Ok(None)
            }
        }
        _ => Ok(None),
    }
}
