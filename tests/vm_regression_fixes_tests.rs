//! Regression tests for rolling hash int overflow, array(set/view), slice assign, heapq class wrapper.

#[cfg(test)]
mod tests {
    use data_code::{run, Value};

    fn assert_bool(source: &str, expected: bool) {
        let result = run(source);
        match result {
            Ok(Value::Bool(b)) => assert_eq!(b, expected, "expr:\n{}", source),
            Ok(v) => panic!("expected Bool, got {:?}\n{}", v, source),
            Err(e) => panic!("error {:?}\n{}", e, source),
        }
    }

    #[test]
    fn array_from_set_materializes() {
        let source = r#"
s = set([3, 1, 2])
a = array(s)
len(a) == 3 and 1 in a and 2 in a and 3 in a
"#;
        assert_bool(source, true);
    }

    #[test]
    fn array_from_slice_view_materializes() {
        let source = r#"
arr = [10, 20, 30]
copy = array(arr[:2])
len(copy) == 2 and copy[0] == 10 and copy[1] == 20
"#;
        assert_bool(source, true);
    }

    #[test]
    fn slice_assign_to_local_is_owned_copy() {
        let source = r#"
keys = [1, 2, 3, 4, 5]
left = keys[:2]
right = keys[2:]
keys = keys[:2]
keys.push(99)
len(left) == 2 and len(right) == 3 and len(keys) == 3 and keys[2] == 99
"#;
        assert_bool(source, true);
    }

    #[test]
    fn btree_split_style_slice_assign() {
        let source = r#"
full_keys = [10, 20, 5, 6, 12]
new_keys = full_keys[2:]
full_keys = full_keys[:2]
full_keys.push(7)
new_keys.push(17)
len(full_keys) == 3 and len(new_keys) == 4 and full_keys[0] == 10 and new_keys[0] == 5
"#;
        assert_bool(source, true);
    }

    #[test]
    fn int_mul_large_no_i32_overflow() {
        let source = r#"
base = 911382323
x = 588671872
(x * base) % 1000000007 == 432582718
"#;
        assert_bool(source, true);
    }

    /// A native call (`print`, `push`, `pop`, ...) inside a user function writes its materialized
    /// argument back into the store cell. For a global container that cell lives in the main
    /// store, so the write-back must not store call-arena element ids (they become null when
    /// the function returns and the call arena is cleared).
    #[test]
    fn global_array_of_objects_survives_native_call_in_function() {
        let source = r#"
users = [{"id": 1}, {"id": 2}, {"id": 3}]
fn show() {
    print(users)
}
fn add() {
    users.push({"id": 4})
}
show()
add()
users[0]["id"] == 1 and users[1]["id"] == 2 and users[2]["id"] == 3 and users[3]["id"] == 4 and len(users) == 4
"#;
        assert_bool(source, true);
    }

    #[test]
    fn global_object_with_nested_arrays_survives_native_call_in_function() {
        let source = r#"
state = {"items": [{"x": 1, "tags": ["a", "b"]}]}
fn touch() {
    print(state)
    state["items"].push({"x": 2, "tags": ["c"]})
    print(state)
}
touch()
state["items"][0]["tags"][1] == "b" and state["items"][1]["x"] == 2 and len(state["items"]) == 2
"#;
        assert_bool(source, true);
    }

    /// Plain dicts are reference values: assigning an element/alias to another variable must share
    /// the same cell so `u["k"] = v` mutates the original (`users[1]` / `a`), even across native
    /// calls (`print`/`len`) that happen before the mutation.
    #[test]
    fn plain_object_alias_mutates_original() {
        let source = r#"
users = [{"id": 1, "name": "Alice"}, {"id": 2, "name": "Bob"}]
u = users[1]
x = len(u)
u["name"] = "Dan"
a = {"name": "x"}
b = a
b["name"] = "y"
arr = [{"n": 1}]
elem = arr[0]
elem["n"] = 2
users[1]["name"] == "Dan" and u["name"] == "Dan" and a["name"] == "y" and b["name"] == "y" and arr[0]["n"] == 2 and elem["n"] == 2
"#;
        for _ in 0..25 {
            assert_bool(source, true);
        }
    }
}
