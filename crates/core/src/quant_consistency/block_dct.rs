//! Exact orthonormal 8x8 DCT-II / DCT-III on one block, in the convention JPEG quantizes in.
//!
//! The whole-plane transforms in `crate::dct` do not help here: JPEG cells live in independent
//! 8x8 blocks, and the alternating projections run the block transform in both directions on
//! every iteration, so a dense matrix product on a fixed-size block is both exact and fast.

use std::sync::LazyLock;

pub(crate) const BLOCK: usize = 8;

/// Row-major 8x8 block of samples (`[row][column]`) or of coefficients.
pub(crate) type Block = [[f64; BLOCK]; BLOCK];

const HALF: usize = BLOCK / 2;

/// The basis rows split by parity: row `k` of `forward` is symmetric (even `k`) or
/// antisymmetric (odd `k`) about the block centre, so each output needs only 4 products of the
/// sums or differences of mirrored samples instead of 8.
struct Basis {
    /// `even[m][n] = a(2m) cos((2n + 1) 2m pi / 16)` for `n < 4`.
    even: [[f64; HALF]; HALF],
    /// `odd[m][n] = a(2m + 1) cos((2n + 1) (2m + 1) pi / 16)` for `n < 4`.
    odd: [[f64; HALF]; HALF],
    even_transposed: [[f64; HALF]; HALF],
    odd_transposed: [[f64; HALF]; HALF],
}

static BASIS: LazyLock<Basis> = LazyLock::new(|| {
    let weight = |k: usize, n: usize| {
        let scale = if k == 0 {
            (1.0 / BLOCK as f64).sqrt()
        } else {
            (2.0 / BLOCK as f64).sqrt()
        };
        scale * (std::f64::consts::PI * (2 * n + 1) as f64 * k as f64 / (2 * BLOCK) as f64).cos()
    };
    let even = std::array::from_fn(|m| std::array::from_fn(|n| weight(2 * m, n)));
    let odd = std::array::from_fn(|m| std::array::from_fn(|n| weight(2 * m + 1, n)));
    Basis {
        even_transposed: transposed_half(&even),
        odd_transposed: transposed_half(&odd),
        even,
        odd,
    }
});

fn transposed(block: &Block) -> Block {
    std::array::from_fn(|row| std::array::from_fn(|column| block[column][row]))
}

/// Dot products of each basis row with a vector of rows, column by column, so the inner loops
/// run over contiguous columns and vectorize.
fn weighted_rows(
    weights: &[[f64; HALF]; HALF],
    rows: &[[f64; BLOCK]; HALF],
) -> [[f64; BLOCK]; HALF] {
    std::array::from_fn(|m| {
        std::array::from_fn(|column| {
            weights[m]
                .iter()
                .zip(rows)
                .map(|(weight, row)| weight * row[column])
                .sum()
        })
    })
}

/// 1-D DCT-II down every column: `out = D block`.
fn forward_columns(block: &Block) -> Block {
    let basis = &*BASIS;
    let sums =
        std::array::from_fn(|n| std::array::from_fn(|c| block[n][c] + block[BLOCK - 1 - n][c]));
    let differences =
        std::array::from_fn(|n| std::array::from_fn(|c| block[n][c] - block[BLOCK - 1 - n][c]));
    let even = weighted_rows(&basis.even, &sums);
    let odd = weighted_rows(&basis.odd, &differences);
    std::array::from_fn(|k| if k % 2 == 0 { even[k / 2] } else { odd[k / 2] })
}

/// 1-D DCT-III down every column: `out = Dᵀ block`, the inverse of [`forward_columns`].
fn inverse_columns(block: &Block) -> Block {
    let basis = &*BASIS;
    let even_inputs = std::array::from_fn(|m| block[2 * m]);
    let odd_inputs = std::array::from_fn(|m| block[2 * m + 1]);
    // Transposed weights: output `n` sums over the coefficients `m` of its parity.
    let even = weighted_rows(&basis.even_transposed, &even_inputs);
    let odd = weighted_rows(&basis.odd_transposed, &odd_inputs);
    std::array::from_fn(|n| {
        let mirrored = n.min(BLOCK - 1 - n);
        std::array::from_fn(|c| {
            if n < HALF {
                even[mirrored][c] + odd[mirrored][c]
            } else {
                even[mirrored][c] - odd[mirrored][c]
            }
        })
    })
}

fn transposed_half(weights: &[[f64; HALF]; HALF]) -> [[f64; HALF]; HALF] {
    std::array::from_fn(|row| std::array::from_fn(|column| weights[column][row]))
}

/// `D X Dᵀ`: coefficient `[a][c]` is the frequency `a` along rows and `c` along columns.
pub(crate) fn forward(samples: &Block) -> Block {
    transposed(&forward_columns(&transposed(&forward_columns(samples))))
}

/// `Dᵀ C D`, the exact inverse of [`forward`].
pub(crate) fn inverse(coefficients: &Block) -> Block {
    transposed(&inverse_columns(&transposed(&inverse_columns(
        coefficients,
    ))))
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXACTNESS: f64 = 1e-12;
    /// Coefficients reach thousands, and the two summation orders differ at the last bits.
    const SUMMATION_ORDER_TOLERANCE: f64 = 1e-9;

    fn test_block() -> Block {
        std::array::from_fn(|row| {
            std::array::from_fn(|column| ((row * 37 + column * 11 + row * column) % 255) as f64)
        })
    }

    #[test]
    fn inverse_undoes_forward_to_machine_precision() {
        let samples = test_block();
        let restored = inverse(&forward(&samples));
        let worst = (0..BLOCK)
            .flat_map(|r| (0..BLOCK).map(move |c| (r, c)))
            .map(|(r, c)| (restored[r][c] - samples[r][c]).abs())
            .fold(0.0, f64::max);
        assert!(worst < EXACTNESS, "worst deviation {worst}");
    }

    #[test]
    fn forward_matches_the_textbook_double_sum() {
        let samples = test_block();
        let coefficients = forward(&samples);
        let alpha = |k: usize| {
            if k == 0 {
                (1.0 / 8.0f64).sqrt()
            } else {
                (2.0 / 8.0f64).sqrt()
            }
        };
        for (a, c) in (0..BLOCK).flat_map(|a| (0..BLOCK).map(move |c| (a, c))) {
            let direct: f64 = (0..BLOCK)
                .flat_map(|i| (0..BLOCK).map(move |j| (i, j)))
                .map(|(i, j)| {
                    let cos = |n: usize, k: usize| {
                        (std::f64::consts::PI * (2 * n + 1) as f64 * k as f64 / 16.0).cos()
                    };
                    samples[i][j] * cos(i, a) * cos(j, c)
                })
                .sum::<f64>()
                * alpha(a)
                * alpha(c);
            assert!((direct - coefficients[a][c]).abs() < SUMMATION_ORDER_TOLERANCE);
        }
    }

    #[test]
    fn transform_preserves_energy() {
        let samples = test_block();
        let energy = |block: &Block| block.iter().flatten().map(|v| v * v).sum::<f64>();
        let relative = (energy(&forward(&samples)) / energy(&samples) - 1.0).abs();
        assert!(relative < EXACTNESS, "relative energy error {relative}");
    }
}
