# Syntax Basics

The minimum set of constructs for your first DataCode programs.

## Output

```datacode
print("Hello, DataCode!")

```

## Variables

```datacode
x = 42
name = "DataCode"
flag = true

```

### Assignment targets

The left-hand side of `=` can be a variable or a chain of member and index accesses. Nested writes update the original object or collection; they do not copy intermediate values.

```datacode
x = 10
x = 20

task = {"id": 1, "done": false}
task.done = true

tasks = [1, 2, 3]
tasks[0] = 10
tasks[-1] = 30          # negative index counts from the end

items = [{"done": false}]
items[0].done = true

users = [{"profile": {"name": "Igor"}}]
users[0].profile.name = "Alex"
users[0].profile["age"] = 23

data = {"user": {"age": 20}}
data["user"]["age"] = 23

matrix = [[1, 2], [3, 4]]
matrix[0][1] = 10

object = {"items": [{"name": "Bob"}]}
object.items[0].name = "Alex"
```

Supported targets are a variable, `this`, or a call result followed by any mix of `.field` and `[index]` steps, for example `get().items[0] = value`.

Ordinary assignment of arrays and objects shares the same value: `copy_task = task` does **not** copy the object. Use `copy(task)` when an independent value is required.

Limitations:

- A bare function call is not a target: `foo() = 1` is an error. `foo().field = 1` is allowed and mutates the returned object or array.
- Strings and tuples cannot be updated by index.
- A slice cannot appear in the middle of a chain (`arr[1:2][0] = x`). Slice assignment `arr[1:3] = [...]` is still supported.
- Literals and operator expressions are not valid targets (`1 = 2`, `[1][0] = 2`).
- Compound assignment (`+=`, `-=`, …) works on variables and on the same member/index chains.

### Three ways to declare a variable

| Syntax | Where | Effect |
|--------|-------|--------|
| `x = …` | top level of a script | implicit **global** variable |
| `global x = …` | anywhere | explicit **global** variable |
| `let x = …` | top level | also **global** (same as `x = …`) |
| `let x = …` | inside a function | new **local** variable in that function |

At the top level of a script, `x = 42` and `let x = 42` behave the same: the variable goes into the shared global namespace.

### `global` — explicit global variable

```datacode
global counter = 0

fn inc() {
    global counter = counter + 1
}

```

`global counter = …` inside a function is needed when the variable is **not yet declared** at the top level, or when you explicitly want to write to a global (as in the increment example).

If a variable is already declared globally (`global x = …` or `let x = …` / `x = …` at the top level), assigning **`x = …` inside a function changes the global `x`**, rather than creating a local copy.

### `let` — local variable inside a function

The **`let`** keyword inside a function creates a **new local** variable that **shadows** a global with the same name. Changes to the local variable **do not affect** the global.

### Example: nested functions (522 vs 900)

A classic example from VM tests — two versions of the same code. The only difference is whether `let` is used for `y` inside the functions.

**With `let` — result `522`:**

```datacode
global x = 1
let y = 2
fn outer() {
    x = 10
    let y = 20          # local y in outer; global y stays 2
    fn inner() {
        x = 100         # global x
        let y = 200     # local y in inner
        return x + y    # 100 + 200 = 300
    }
    return inner() + x + y   # 300 + 100 + 20 = 420
}
outer() + x + y              # 420 + 100 + 2 = 522

```

**Without `let` (only `y = …`) — result `900`:**

```datacode
global x = 1
let y = 2
fn outer() {
    x = 10
    y = 20              # y is already global → y = 20 for everyone
    fn inner() {
        x = 100
        y = 200         # global y = 200
        return x + y    # 300
    }
    return inner() + x + y   # 300 + 100 + 200 = 600
}
outer() + x + y              # 600 + 100 + 200 = 900

```

Step by step for the **with `let`** variant:

| Step | What happens |
|------|--------------|
| `inner()` | `x = 100` (global), local `y = 200` → returns **300** |
| end of `outer()` | 300 + `x`(100) + local `y`(20) = **420** |
| top level | 420 + `x`(100) + global `y`(2) = **522** |

Step by step for the **without `let`** variant:

| Step | What happens |
|------|--------------|
| `inner()` | global `x = 100`, `y = 200` → **300** |
| end of `outer()` | 300 + 100 + 200 = **600** |
| top level | 600 + 100 + 200 = **900** |

**Rule:** inside a function, **`let y = …`** always creates a local `y`. Assigning **`y = …`** without `let` updates the **global** `y` if it already exists (declared via `global`, `let`, or `=` at the top level). If there is no global `y`, `y = …` creates a new local variable.

For **`x`** in both variants: `global x = 1` makes `x` global, so `x = 10` and `x = 100` inside functions change the same global variable.

### Quick cheat sheet

```datacode
global shared = 0     # explicit global

fn example() {
    let local = 1     # local, not visible outside
    shared = 2        # changes global shared (already declared)
    temp = 3          # new local (no global temp)
}

```

## Arithmetic and strings

```datacode
sum = 10 + 3 * 2
text = "Hello, " + name
length = len(text)

```

Operators: `+`, `-`, `*`, `/`, unary `-`.

## Comments

```datacode
# single-line comment

```

## Code blocks

Code is grouped with curly braces `{ ... }` — in conditions, loops, functions, and classes.

## Related sections

- [if / else](./04-if-else.md) — conditions
- [loops](./05-loops.md) — repetition
- [functions](./06-functions.md) — named blocks of code, nested `fn`
- [strings and interpolation](./02-strings-and-interpolation.md) — `${expr}` in strings

## Examples

| File | Topic |
|------|-------|
| [`hello.dc`](../../../examples/en/01-basics/hello.dc) | `print()` |
| [`variables.dc`](../../../examples/en/01-basics/variables.dc) | assignment |
| [`arithmetic.dc`](../../../examples/en/01-basics/arithmetic.dc) | operators |
| [`strings.dc`](../../../examples/en/01-basics/strings.dc) | strings, `len()` |
| [`global_local.dc`](../../../examples/en/01-basics/global_local.dc) | `global`, recursion and global `x` |

More: [1 — Examples / 01-basics](../1-examples/01-basics.md)
