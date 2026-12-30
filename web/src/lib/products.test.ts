import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

test("the matrix products the neural bots play with in the browser are right", async () => {
  // Built from games/graphite/ml/play/products.c, which has the arguments. Pyodide shares its memory in the same way.
  const file = readFileSync(new URL("../../../games/graphite/ml/play/products.wasm", import.meta.url));
  const memory = new WebAssembly.Memory({ initial: 4 });
  const at = (value: number, mutable = false) => new WebAssembly.Global({ value: "i32", mutable }, value);
  const env = { memory, __memory_base: at(0), __table_base: at(0), __stack_pointer: at(65536, true) };
  const { instance } = await WebAssembly.instantiate(file, { env });
  const [count, n, k, m] = [2, 5, 6, 11];
  const numbers = (start: number, length: number) => new Float32Array(memory.buffer, 65536 + start * 4, length);
  const a = numbers(0, count * n * k).map((_, i) => Math.sin(i));
  const b = numbers(1000, count * k * m).map((_, i) => Math.cos(i));
  numbers(0, a.length).set(a);
  numbers(1000, b.length).set(b);
  (instance.exports.products as (...args: number[]) => void)(65536, 69536, count, n, k, m, 73536);
  numbers(2000, count * n * m).forEach((found, i) => {
    const [matrix, row, column] = [Math.floor(i / (n * m)), Math.floor(i / m) % n, i % m];
    let expected = 0;
    for (let j = 0; j < k; j++) expected += a[(matrix * n + row) * k + j] * b[(matrix * k + j) * m + column];
    assert.ok(Math.abs(found - expected) < 1e-5, `${found} should be ${expected}`);
  });
});
