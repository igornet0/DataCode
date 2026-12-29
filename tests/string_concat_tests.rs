use data_code::{run, Value};

fn eval_string(source: &str) -> String {
    match run(source) {
        Ok(Value::String(s)) => s,
        Ok(v) => panic!("Expected string result, got {:?}", v),
        Err(e) => panic!("Execution error: {:?}", e),
    }
}

#[test]
fn function_with_default_param_and_string_plus() {
    let source = r#"
        fn hello(name = "мир") {
            return "Привет, " + name + "!"
        }
        hello()
    "#;
    assert_eq!(eval_string(source), "Привет, мир!");
}

#[test]
fn function_with_explicit_string_argument() {
    let source = r#"
        fn hello(name = "мир") {
            return "Привет, " + name + "!"
        }
        hello("Игорь")
    "#;
    assert_eq!(eval_string(source), "Привет, Игорь!");
}

#[test]
fn concatenates_string_literals_and_variables() {
    assert_eq!(eval_string(r#""a" + "b" + "c""#), "abc");
    assert_eq!(
        eval_string(
            r#"
            first = "hello"
            second = "world"
            first + " " + second
            "#
        ),
        "hello world"
    );
}

#[test]
fn concatenates_strings_with_numbers_and_booleans() {
    assert_eq!(eval_string(r#""n=" + 42"#), "n=42");
    assert_eq!(eval_string(r#"42 + "=n""#), "42=n");
    assert_eq!(eval_string(r#""f=" + 3.14"#), "f=3.14");
    assert_eq!(eval_string(r#"3.14 + "=f""#), "3.14=f");
    assert_eq!(eval_string(r#""b=" + true"#), "b=true");
    assert_eq!(eval_string(r#"false + "=b""#), "false=b");
}

#[test]
fn concatenates_strings_with_null_collections_and_objects() {
    assert_eq!(eval_string(r#""n=" + null"#), "n=null");
    assert_eq!(eval_string(r#"null + "=n""#), "null=n");
    assert_eq!(eval_string(r#""a=" + [1, 2]"#), "a=[1, 2]");
    assert_eq!(eval_string(r#"(1, 2) + "=t""#), "(1, 2)=t");
    assert_eq!(eval_string(r#""d=" + {"a": 1}"#), "d={a: 1}");

    let source = r#"
        cls Box {
            v: str
            new Box(v: str) { this.v = v }
            fn @string() -> str { return "Box(" + this.v + ")" }
        }
        b = Box("ok")
        "got " + b + ", " + b + "!"
    "#;
    assert_eq!(eval_string(source), "got Box(ok), Box(ok)!");
}

#[test]
fn plus_equals_concatenates_strings_and_scalars() {
    let source = r#"
        fn build() {
            s = "a"
            s += "b"
            s += 1
            s += true
            s += null
            return s
        }
        build()
    "#;
    assert_eq!(eval_string(source), "ab1truenull");
}

#[test]
fn constant_folded_default_concatenation() {
    let source = r#"
        fn value(v = "a" + 1 + true + null) { return v }
        value()
    "#;
    assert_eq!(eval_string(source), "a1truenull");
}
