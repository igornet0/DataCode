//! Integration tests for assignment targets: variables, members, indexes, and nested chains.

use data_code::{run, LangError, Value};

fn assert_number(source: &str, expected: f64) {
    match run(source) {
        Ok(v) if v.as_ieee_f64() == Some(expected) => {}
        Ok(v) => panic!("expected numeric({expected}), got {v:?}\nsource:\n{source}"),
        Err(e) => panic!("error: {e:?}\nsource:\n{source}"),
    }
}

fn assert_bool(source: &str, expected: bool) {
    match run(source) {
        Ok(Value::Bool(v)) => assert_eq!(v, expected, "source:\n{source}"),
        Ok(v) => panic!("expected Bool({expected}), got {v:?}\nsource:\n{source}"),
        Err(e) => panic!("error: {e:?}\nsource:\n{source}"),
    }
}

fn assert_string(source: &str, expected: &str) {
    match run(source) {
        Ok(Value::String(v)) => assert_eq!(v, expected, "source:\n{source}"),
        Ok(v) => panic!("expected String({expected:?}), got {v:?}\nsource:\n{source}"),
        Err(e) => panic!("error: {e:?}\nsource:\n{source}"),
    }
}

fn error_message(source: &str) -> String {
    match run(source) {
        Err(e) => format!("{e:?}"),
        Ok(v) => panic!("expected error, got {v:?}\nsource:\n{source}"),
    }
}

fn assert_error_contains(source: &str, needle: &str) {
    let message = error_message(source);
    assert!(
        message.contains(needle),
        "expected error containing {needle:?}, got {message}\nsource:\n{source}"
    );
}

// ========== A. Variable assignment ==========

#[test]
fn variable_primary_assignment() {
    assert_number("x = 10\nx", 10.0);
}

#[test]
fn variable_reassignment() {
    assert_number("x = 10\nx = 20\nx", 20.0);
}

#[test]
fn variable_assignment_of_different_types() {
    assert_string("x = 10\nx = \"hi\"\nx", "hi");
    assert_bool("x = \"hi\"\nx = true\nx", true);
    assert_number("x = true\nx = 3\nx", 3.0);
}

// ========== B. Property assignment ==========

#[test]
fn property_update_existing_field() {
    assert_bool(
        r#"
        task = {"id": 1, "done": false}
        task.done = true
        task.done
        "#,
        true,
    );
}

#[test]
fn property_add_new_field() {
    assert_number(
        r#"
        task = {"id": 1}
        task.extra = 5
        task.extra
        "#,
        5.0,
    );
}

#[test]
fn property_update_nested_field() {
    assert_string(
        r#"
        user = {"profile": {"name": "Igor"}}
        user.profile.name = "Alex"
        user.profile.name
        "#,
        "Alex",
    );
}

#[test]
fn property_update_several_fields() {
    assert_number(
        r#"
        task = {"id": 1, "done": false}
        task.id = 2
        task.done = true
        task.id
        "#,
        2.0,
    );
}

// ========== C. Index assignment ==========

#[test]
fn index_replace_list_element() {
    assert_number(
        r#"
        tasks = [1, 2, 3]
        tasks[0] = 10
        tasks[0]
        "#,
        10.0,
    );
}

#[test]
fn index_replace_negative_index() {
    assert_number(
        r#"
        tasks = [1, 2, 3]
        tasks[-1] = 30
        tasks[2]
        "#,
        30.0,
    );
}

#[test]
fn index_negative_out_of_bounds_is_error() {
    assert_error_contains(
        r#"
        tasks = [1, 2, 3]
        tasks[-10] = 1
        "#,
        "out of bounds",
    );
}

#[test]
fn index_positive_past_end_grows_array() {
    // DataCode array stores currently extend the list with nulls for a past-the-end write.
    assert_number(
        r#"
        tasks = [1]
        tasks[3] = 9
        len(tasks)
        "#,
        4.0,
    );
    assert_number(
        r#"
        tasks = [1]
        tasks[3] = 9
        tasks[3]
        "#,
        9.0,
    );
}

#[test]
fn index_replace_nested_list_element() {
    assert_number(
        r#"
        matrix = [[1, 2], [3, 4]]
        matrix[0][1] = 10
        matrix[0][1]
        "#,
        10.0,
    );
}

// ========== D. Combined access ==========

#[test]
fn combined_index_then_member() {
    assert_bool(
        r#"
        tasks = [{"done": false}]
        tasks[0].done = true
        tasks[0].done
        "#,
        true,
    );
}

#[test]
fn combined_nested_profile_name() {
    assert_string(
        r#"
        users = [{"profile": {"name": "Igor"}}]
        users[0].profile.name = "Alex"
        users[0].profile.name
        "#,
        "Alex",
    );
}

#[test]
fn combined_nested_dict_keys() {
    assert_number(
        r#"
        data = {"user": {"age": 20}}
        data["user"]["age"] = 23
        data["user"]["age"]
        "#,
        23.0,
    );
}

#[test]
fn combined_matrix_index() {
    assert_number(
        r#"
        matrix = [[1, 2], [3, 4]]
        matrix[0][1] = 10
        matrix[0][1]
        "#,
        10.0,
    );
}

#[test]
fn combined_member_index_member() {
    assert_string(
        r#"
        object = {"items": [{"name": "Bob"}]}
        object.items[0].name = "Alex"
        object.items[0].name
        "#,
        "Alex",
    );
}

#[test]
fn combined_index_member_index() {
    assert_number(
        r#"
        users = [{"profile": {"age": 20}}]
        users[0].profile["age"] = 23
        users[0].profile.age
        "#,
        23.0,
    );
}

// ========== E. Reference semantics ==========

#[test]
fn assignment_shares_object_and_list_references() {
    // Ordinary assignment does not copy containers: task, copy_task and tasks[0]
    // refer to the same object, so mutating through the list is visible everywhere.
    assert_bool(
        r#"
        task = {"done": false}
        copy_task = task
        tasks = [copy_task]
        tasks[0].done = true
        task.done and copy_task.done and tasks[0].done
        "#,
        true,
    );
}

#[test]
fn copy_builtin_breaks_shared_mutation() {
    assert_bool(
        r#"
        task = {"done": false}
        copy_task = copy(task)
        tasks = [copy_task]
        tasks[0].done = true
        task.done
        "#,
        false,
    );
}

// ========== F. Error scenarios ==========

#[test]
fn error_index_unsupported_type() {
    assert_error_contains(
        "n = 5\nn[0] = 1",
        "SetArrayElement only supports arrays and objects",
    );
}

#[test]
fn error_negative_index_out_of_bounds() {
    assert_error_contains("tasks = [1]\ntasks[-4] = 2", "out of bounds");
}

#[test]
fn error_missing_intermediate_dict_key() {
    assert_error_contains(
        r#"
        data = {"user": {"age": 20}}
        data["missing"]["age"] = 1
        "#,
        "KeyError",
    );
}

#[test]
fn error_assign_into_immutable_string() {
    assert_error_contains(
        r#"
        s = "ab"
        s[0] = "c"
        "#,
        "SetArrayElement only supports arrays and objects",
    );
}

#[test]
fn error_assign_into_string_literal() {
    match run("\"ab\"[0] = \"c\"") {
        Err(LangError::ParseError { message, .. }) => {
            assert!(
                message.contains("Invalid assignment target")
                    || message.contains("strings are immutable"),
                "{message}"
            );
        }
        other => panic!("expected parse error, got {other:?}"),
    }
}

#[test]
fn error_assign_into_tuple_element() {
    assert_error_contains(
        r#"
        t = (1, 2)
        t[0] = 9
        "#,
        "Tuple",
    );
}

#[test]
fn error_invalid_assignment_target_literal() {
    match run("1 = 2") {
        Err(LangError::ParseError { message, .. }) => {
            assert!(message.contains("Invalid assignment target"), "{message}");
        }
        other => panic!("expected parse error, got {other:?}"),
    }
}

#[test]
fn error_assign_to_function_call_result() {
    match run("fn foo() { return 1 }\nfoo() = 2") {
        Err(LangError::ParseError { message, .. }) => {
            assert!(message.contains("Invalid assignment target"), "{message}");
        }
        other => panic!("expected parse error, got {other:?}"),
    }
}

#[test]
fn call_result_member_assignment_mutates_returned_object() {
    // A call result may be the root of an access chain. The returned object is a
    // reference, so the write succeeds even if the temporary is not stored.
    assert_number(
        r#"
        fn make() {
            return {"n": 1}
        }
        make().n = 7
        7
        "#,
        7.0,
    );
}

// ========== G. Regression / existing forms ==========

#[test]
fn regression_plain_variables_objects_lists_dicts() {
    assert_number(
        r#"
        x = 1
        obj = {"a": 2}
        arr = [3]
        d = {"k": 4}
        x + obj.a + arr[0] + d["k"]
        "#,
        10.0,
    );
}

#[test]
fn regression_compound_variable_assignment() {
    assert_number("x = 1\nx += 2\nx", 3.0);
}

#[test]
fn regression_compound_index_assignment() {
    assert_number(
        r#"
        dp = [0, 10, 0]
        dp[1] += 5
        dp[1]
        "#,
        15.0,
    );
}

#[test]
fn regression_compound_property_assignment() {
    assert_number(
        r#"
        obj = {"n": 1}
        obj.n += 2
        obj.n
        "#,
        3.0,
    );
}

#[test]
fn regression_compound_nested_assignment() {
    assert_number(
        r#"
        matrix = [[1, 2], [3, 4]]
        matrix[0][1] += 10
        matrix[0][1]
        "#,
        12.0,
    );
}

#[test]
fn regression_compound_dict_key_assignment() {
    assert_number(
        r#"
        freq = {}
        freq["a"] = 1
        freq["a"] += 1
        freq["a"]
        "#,
        2.0,
    );
}

#[test]
fn nested_index_expression_is_evaluated_once() {
    assert_number(
        r#"
        state = {"n": 0}
        fn idx() {
            state.n = state.n + 1
            return 0
        }
        arr = [{"n": 1}]
        arr[idx()].n = 7
        state.n
        "#,
        1.0,
    );
}

#[test]
fn original_todo_assignment_example_runs() {
    assert_bool(
        r#"
        task = {
            "id": 1,
            "title": "first task",
            "description": "first task description",
            "done": false
        }
        task.done = true
        copy_task = task
        copy_task.done = false
        tasks = [copy_task]
        tasks[0].done = true
        tasks[0].done
        "#,
        true,
    );
}

#[test]
fn unpack_property_targets() {
    assert_number(
        r#"
        obj = {"x": 0, "y": 0}
        obj.x, obj.y = 3, 4
        obj.x + obj.y
        "#,
        7.0,
    );
}

#[test]
fn slice_assignment_still_works() {
    assert_number(
        r#"
        arr = [1, 2, 3, 4, 5]
        arr[1:3] = [20, 30]
        arr[1] + arr[2]
        "#,
        50.0,
    );
}
