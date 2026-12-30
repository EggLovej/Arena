/* Matrix products for the networks in the browser (see products.py).
 *
 * The columns of b are copied into panels of 8, which lie next to each other in memory, and 4 rows of a
 * are multiplied by a panel at a time. All of that fits the processor's fastest memory and its vectors
 * of 4 numbers.
 */

typedef float Four __attribute__((vector_size(16), aligned(4)));

enum { ROWS = 4, COLUMNS = 8 };

/* out (n x m) = a (n x k) times b (k x m), for each of count matrices after one another. */
void products(const float *a, const float *b, int count, int n, int k, int m, float *out) {
    float panel[k * COLUMNS];
    for (; count > 0; count--, a += n * k, b += k * m, out += n * m)
        for (int column = 0; column < m; column += COLUMNS) {
            int columns = m - column < COLUMNS ? m - column : COLUMNS;
            for (int i = 0; i < k * COLUMNS; i++)
                panel[i] = i % COLUMNS < columns ? b[i / COLUMNS * m + column + i % COLUMNS] : 0;
            for (int row = 0; row < n; row += ROWS) {
                int rows = n - row < ROWS ? n - row : ROWS;
                Four sums[ROWS][2] = {0};
                for (int i = 0; i < k; i++) {
                    Four left = *(Four *)(panel + i * COLUMNS), right = *(Four *)(panel + i * COLUMNS + 4);
                    for (int r = 0; r < ROWS; r++) { /* past the last row, the first one again */
                        float value = a[(row + (r < rows ? r : 0)) * k + i];
                        sums[r][0] += value * left;
                        sums[r][1] += value * right;
                    }
                }
                for (int r = 0; r < rows; r++)
                    for (int c = 0; c < columns; c++) out[(row + r) * m + column + c] = sums[r][c / 4][c % 4];
            }
        }
}
