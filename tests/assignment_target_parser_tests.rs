//! Parser unit tests for assignment targets (`AssignTargetExpr` chains).

use data_code::common::error::LangError;
use data_code::lexer::Lexer;
use data_code::parser::ast::{AssignStep, Expr};
use data_code::parser::{Parser, Stmt};

fn parse(source: &str) -> Vec<Stmt> {
    let mut lexer = Lexer::new(source);
    let tokens = lexer.tokenize().expect("tokenize");
    let mut parser = Parser::new(tokens);
    parser.parse().expect("parse")
}

fn parse_error(source: &str) -> String {
    let mut lexer = Lexer::new(source);
    let tokens = lexer.tokenize().expect("tokenize");
    let mut parser = Parser::new(tokens);
    match parser.parse() {
        Err(LangError::ParseError { message, .. }) => message,
        Ok(_) => panic!("expected parse error for: {source}"),
        Err(e) => panic!("expected ParseError, got {e:?}"),
    }
}

fn assign_expr(source: &str) -> Expr {
    let stmts = parse(source);
    match stmts.into_iter().next() {
        Some(Stmt::Expr {
            expr: expr @ Expr::Assign { .. },
            ..
        }) => expr,
        other => panic!("expected Assign statement, got {other:?}"),
    }
}

fn assign_op_expr(source: &str) -> Expr {
    let stmts = parse(source);
    match stmts.into_iter().next() {
        Some(Stmt::Expr {
            expr: expr @ Expr::AssignOp { .. },
            ..
        }) => expr,
        other => panic!("expected AssignOp statement, got {other:?}"),
    }
}

fn target_steps(expr: &Expr) -> &[AssignStep] {
    match expr {
        Expr::Assign { target, .. } | Expr::AssignOp { target, .. } => &target.steps,
        other => panic!("expected assignment, got {other:?}"),
    }
}

fn root_is_variable(expr: &Expr, expected: &str) {
    match expr {
        Expr::Assign { target, .. } | Expr::AssignOp { target, .. } => match target.root.as_ref() {
            Expr::Variable { name, .. } => assert_eq!(name, expected),
            other => panic!("expected variable root, got {other:?}"),
        },
        other => panic!("expected assignment, got {other:?}"),
    }
}

#[test]
fn parse_variable_assignment_has_empty_steps() {
    let expr = assign_expr("x = 10");
    root_is_variable(&expr, "x");
    assert!(target_steps(&expr).is_empty());
}

#[test]
fn parse_property_assignment_is_member_step() {
    let expr = assign_expr("task.done = true");
    root_is_variable(&expr, "task");
    match target_steps(&expr) {
        [AssignStep::Member { name, .. }] => assert_eq!(name, "done"),
        other => panic!("expected one member step, got {other:?}"),
    }
}

#[test]
fn parse_index_assignment_is_index_step() {
    let expr = assign_expr("tasks[0] = 10");
    root_is_variable(&expr, "tasks");
    assert!(matches!(target_steps(&expr), [AssignStep::Index { .. }]));
}

#[test]
fn parse_index_then_member_chain() {
    let expr = assign_expr("tasks[0].done = true");
    root_is_variable(&expr, "tasks");
    match target_steps(&expr) {
        [AssignStep::Index { .. }, AssignStep::Member { name, .. }] => {
            assert_eq!(name, "done");
        }
        other => panic!("expected index then member, got {other:?}"),
    }
}

#[test]
fn parse_nested_member_chain() {
    let expr = assign_expr("users[0].profile.name = \"Alex\"");
    root_is_variable(&expr, "users");
    match target_steps(&expr) {
        [AssignStep::Index { .. }, AssignStep::Member { name: a, .. }, AssignStep::Member { name: b, .. }] =>
        {
            assert_eq!(a, "profile");
            assert_eq!(b, "name");
        }
        other => panic!("expected index + two members, got {other:?}"),
    }
}

#[test]
fn parse_nested_dict_index_chain() {
    let expr = assign_expr("data[\"user\"][\"age\"] = 23");
    root_is_variable(&expr, "data");
    assert_eq!(target_steps(&expr).len(), 2);
    assert!(target_steps(&expr)
        .iter()
        .all(|step| matches!(step, AssignStep::Index { .. })));
}

#[test]
fn parse_nested_array_index_chain() {
    let expr = assign_expr("matrix[0][1] = 10");
    root_is_variable(&expr, "matrix");
    assert_eq!(target_steps(&expr).len(), 2);
}

#[test]
fn parse_member_then_index_then_member() {
    let expr = assign_expr("object.items[0].name = \"Alex\"");
    root_is_variable(&expr, "object");
    match target_steps(&expr) {
        [AssignStep::Member { name: items, .. }, AssignStep::Index { .. }, AssignStep::Member { name: field, .. }] =>
        {
            assert_eq!(items, "items");
            assert_eq!(field, "name");
        }
        other => panic!("expected member/index/member, got {other:?}"),
    }
}

#[test]
fn parse_mixed_member_and_index_on_profile() {
    let expr = assign_expr("users[0].profile[\"age\"] = 23");
    root_is_variable(&expr, "users");
    match target_steps(&expr) {
        [AssignStep::Index { .. }, AssignStep::Member { name, .. }, AssignStep::Index { .. }] => {
            assert_eq!(name, "profile");
        }
        other => panic!("expected index/member/index, got {other:?}"),
    }
}

#[test]
fn parse_compound_index_assignment_keeps_target_chain() {
    let expr = assign_op_expr("tasks[0] += 1");
    root_is_variable(&expr, "tasks");
    assert!(matches!(target_steps(&expr), [AssignStep::Index { .. }]));
}

#[test]
fn parse_compound_nested_member_assignment() {
    let expr = assign_op_expr("users[0].profile.age += 1");
    assert_eq!(target_steps(&expr).len(), 3);
}

#[test]
fn reject_literal_assignment_target() {
    let message = parse_error("1 = 2");
    assert!(
        message.contains("Invalid assignment target"),
        "got {message}"
    );
}

#[test]
fn reject_binary_assignment_target() {
    let message = parse_error("(a + b) = 1");
    assert!(
        message.contains("Invalid assignment target"),
        "got {message}"
    );
}

#[test]
fn reject_array_literal_assignment_target() {
    let message = parse_error("[1][0] = 2");
    assert!(
        message.contains("Invalid assignment target"),
        "got {message}"
    );
}

#[test]
fn reject_bare_call_assignment_target() {
    let message = parse_error("foo() = 1");
    assert!(
        message.contains("Invalid assignment target"),
        "got {message}"
    );
}

#[test]
fn accept_call_result_member_assignment_target() {
    let expr = assign_expr("get().items[0] = 1");
    match &expr {
        Expr::Assign { target, .. } => {
            assert!(matches!(target.root.as_ref(), Expr::Call { .. }));
            assert_eq!(target.steps.len(), 2);
        }
        other => panic!("expected Assign, got {other:?}"),
    }
}
