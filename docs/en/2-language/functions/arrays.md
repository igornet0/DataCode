# Array Functions

← [Built-in Functions](./README.md)

**📚 Examples:** [`examples/en/01-basics/`](../../../examples/en/01-basics/), [`examples/en/06-loops/`](../../../examples/en/06-loops/)

### `push(array, item)`

Appends an element to the end of an array (mutates the original array).

**Arguments:**
- `array` (array) — array to modify
- `item` (any) — element to append

**Returns:** `array` — the same array (for chaining)

**Examples:**
```datacode
arr = [1, 2, 3]
push(arr, 4)        # arr is now [1, 2, 3, 4]
push(arr, "hello")  # arr is now [1, 2, 3, 4, "hello"]

```

---

### `pop(array)`

Removes and returns the last element of an array.

**Arguments:**
- `array` (array) — array to modify

**Returns:** `any` — last element, or `null` if array is empty or argument is not an array

**Examples:**
```datacode
arr = [1, 2, 3]
pop(arr)     # returns 3, arr is now [1, 2]
pop(arr)     # returns 2, arr is now [1]
pop([])      # null

```

---

### `clear(array)`

Removes every element and keeps the same array object when possible.

**Arguments:**
- `array` (array) — array to modify

**Returns:** `array` — the same array (now empty)

On an `ArrayView`, `clear` returns a new empty array and leaves the source collection unchanged.

**Examples:**
```datacode
arr = [1, 2, 3]
arr.clear()
print(arr)      # []
print(len(arr)) # 0

```

---

### `index(array, value, start=0, stop=MAX)`

Returns the index of the first matching element. Comparison uses the same equality as `in`, `remove`, and `count`.

**Arguments:**
- `array` (array) — array or array view
- `value` (any) — value to find
- `start` (int, optional) — search start; negative counts from the end
- `stop` (int, optional) — search end (exclusive); negative counts from the end

**Returns:** `number` — index of the first match

If the value is missing, raises `ValueError`.

**Examples:**
```datacode
arr = [10, 20, 30, 20, 40]
print(arr.index(20))       # 1
print(arr.index(20, 2))    # 3
print(arr.index(20, 0, 2)) # 1

```

---

### `insert(array, index, value)`

Inserts an element before the given index. Negative indices count from the end. Indices outside the array are clamped to the nearest end.

**Arguments:**
- `array` (array) — array to modify
- `index` (int) — insertion position
- `value` (any) — element to insert

**Returns:** `array` — the same array

On an `ArrayView`, `insert` returns a new array built from the window and leaves the source collection unchanged.

**Examples:**
```datacode
arr = [10, 20, 30]
arr.insert(1, 99)
print(arr)  # [10, 99, 20, 30]

```

---

### `remove(array, value)`

Removes the first matching element. Comparison uses the same equality as `index`.

**Arguments:**
- `array` (array) — array to modify
- `value` (any) — value to remove

**Returns:** `array` — the same array

If the value is missing, raises `ValueError`. On an `ArrayView`, `remove` returns a new array built from the window and leaves the source collection unchanged.

**Examples:**
```datacode
arr = [10, 20, 30, 20]
arr.remove(20)
print(arr)  # [10, 30, 20]

```

---

### `unique(array)`

Returns a new array with unique elements (preserves order of first occurrence).

**Arguments:**
- `array` (array) — array to process

**Returns:** `array` — new array with unique elements, or `null` if argument is not an array

**Examples:**
```datacode
unique([1, 2, 2, 3, 1])        # [1, 2, 3]
unique(["a", "b", "a", "c"])   # ["a", "b", "c"]

```

---

### `reverse(array)`

Reverses element order in an array (mutates the original array).

**Arguments:**
- `array` (array) — array to modify

**Returns:** `array` — same array with reversed order

**Examples:**
```datacode
arr = [1, 2, 3]
reverse(arr)  # arr is now [3, 2, 1]

```

---

### `sort(array)`

Sorts array elements by string representation (mutates the original array).

**Arguments:**
- `array` (array) — array to sort

**Returns:** `array` — sorted array

**Examples:**
```datacode
arr = [3, 1, 2]
sort(arr)  # arr is now [1, 2, 3]

arr2 = ["c", "a", "b"]
sort(arr2)  # arr2 is now ["a", "b", "c"]

```

---

### `sum(array)`

Computes the sum of all numbers in an array.

**Arguments:**
- `array` (array) — array of numbers

**Returns:** `number` — sum, or `0` if there are no numbers or argument is not an array

**Examples:**
```datacode
sum([1, 2, 3])        # 6
sum([10, 20, 30])     # 60
sum([1.5, 2.5, 3.0])  # 7.0

```

---

### `average(array)`

Computes the arithmetic mean of numbers in an array.

**Arguments:**
- `array` (array) — array of numbers

**Returns:** `number` — average, or `0` if there are no numbers or argument is not an array

**Examples:**
```datacode
average([1, 2, 3])        # 2.0
average([10, 20, 30])     # 20.0
average([1.5, 2.5, 3.0])  # 2.3333333333333335

```

---

### `count(array)` / `count(array, value)`

With one argument, returns the number of elements. With a second argument, returns how many elements match `value`. The method form `arr.count()` / `arr.count(value)` uses the same implementation.

**Arguments:**
- `array` (array) — array, array view, or table column
- `value` (any, optional) — value to count

**Returns:** `number` — length, or match count; `0` if the argument is not an array

**Examples:**
```datacode
count([1, 2, 3])      # 3
count([])             # 0
count(["a", "b"])     # 2

arr = [10, 20, 20, 30, 20]
print(count(arr, 20)) # 3
print(arr.count(20))  # 3

```

---

### `map(collection, fn | native)`

Transforms each element of an array (or array view) and returns a **new array of the same length**.

- `fn(x) => ...` — one argument per element.
- `fn(x, i) => ...` — value and numeric index `i` (zero-based).
- `str` (or any **single-argument** builtin call) — applied to each element.

**Returns:** `array` or error on callback failure.

---

### `filter(collection, predicate)`

Keeps elements in order where the predicate is truthy. **User functions only** (not raw natives).

- `fn(x) => ...` or `fn(x, i) => ...` — same arity rules as `map`.

**Returns:** new `array` (length not greater than source).

---

### `reduce(collection, fn, initial)`

Folds an array with **required** `initial`. Callback must have arity 2: `(acc, item)`.

`reduce([], fn, initial)` returns `initial` without calling the function.

A `reduce` variant **without** initial value is **not** supported.

**Returns:** single value.

---

### `any(collection)` / `all(collection)`

- `any` — `true` if **at least one** element is truthy.
- `all` — `true` if **all** elements are truthy and collection is **not empty**.

Support arrays and lazy iterables (for example result of `map`).

**Examples:**
```datacode
any([0, false, 1])    # true
all([1, 2, 3])        # true
all([])               # false
```

---

### `enum(iterable)`

Lazy wrapper `(index, element)` for `for i, x in enum(arr)` loops.

**Arguments:**
- `iterable` (array | tuple | string | table)

**Returns:** enumerate-iterable, or `null`

---

### `array_with_capacity(n)`

Empty array with pre-allocated capacity (handy before a loop with `push`).

**Arguments:**
- `n` (int) — capacity, `0 … 1_000_000_000`

**Returns:** `array`

**Examples:**
```datacode
buf = array_with_capacity(1000)
```

---

### `set()` / `set(iterable)`

Creates a set: empty or from iterable elements (elements must be hashable).

**Arguments:**
- optionally one iterable: `array`, table column, `tuple`, `set`, `string`, generator, etc. (same types as `for-in` / `set.update`)

**Returns:** `set`

**Examples:**
```datacode
s = set()
s = set([1, 2, 2, 3])          # set with unique elements
s = set(orders.region_id)      # unique values from a table column
```

A non-iterable (`set(123)`) raises `TypeError`. Iterating a **table** yields row objects (unhashable) — for unique column values use `set(table.col)`, not `set(table)`.

Set methods: `.add()`, `.remove()`, `.copy()`, etc. — see [Object](../data-types/object.md).

---
