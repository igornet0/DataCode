#[test]
fn probe_compound() {
    let src = r#"
a = [1, 2, 3]
a[1] += 10
print(a)
"#;
    let r = data_code::run(src);
    println!("R1: {:?}", r);
}
#[test]
fn probe_simple() {
    let src = r#"
b = [1, 2, 3]
b[1] = 10
print(b)
"#;
    let r = data_code::run(src);
    println!("R2: {:?}", r);
}
