use std::ops::{Add, Mul, Sub};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct Matrix {
    rows: usize,
    columns: usize,
    data: Vec<f32>, // row-major
}

impl Matrix {
    pub fn new(rows: usize, columns: usize) -> Self {
        Matrix {
            rows,
            columns,
            data: vec![0.0; rows * columns],
        }
    }

    pub fn new_filled(rows: usize, columns: usize, value: f32) -> Self {
        Matrix {
            rows,
            columns,
            data: vec![value; rows * columns],
        }
    }

    pub fn load(rows: usize, columns: usize, file: impl AsRef<Path>) -> std::io::Result<Vec<Self>> {
        let bytes = std::fs::read(file)?;
        let data: Vec<f32> = bytes
            .into_chunks::<4>()
            .into_iter()
            .map(|chunk| f32::from_le_bytes(chunk))
            .collect();

        let chunk_size = rows * columns;
        let matrices = data
            .chunks_exact(chunk_size)
            .map(|data| Matrix {
                rows,
                columns,
                data: data.to_vec(),
            })
            .collect();

        Ok(matrices)
    }

    pub fn one_hot(&self, columns: usize) -> Option<Matrix> {
        (self.rows == 1 && self.columns == 1).then(|| Matrix {
            rows: 1,
            columns,
            data: (0..columns)
                .map(|idx| (idx == self.data[0] as usize) as u32 as f32)
                .collect(),
        })
    }

    pub fn scale(&self, scale: f32) -> Self {
        Matrix {
            rows: self.rows,
            columns: self.columns,
            data: self.data.iter().map(|&value| value * scale).collect(),
        }
    }

    pub fn transpose(&self) -> Self {
        Matrix {
            rows: self.columns,
            columns: self.rows,
            data: (0..self.columns)
                .flat_map(|col| (0..self.rows).map(move |row| self.data[col + row * self.columns]))
                .collect(),
        }
    }

    pub fn sum(&self) -> f32 {
        self.data.iter().sum()
    }

    pub fn relu(&self) -> Self {
        Matrix {
            rows: self.rows,
            columns: self.columns,
            data: self.data.iter().map(|&value| value.max(0.0)).collect(),
        }
    }

    pub fn softmax(&self) -> Self {
        let data_exp = self
            .data
            .iter()
            .map(|&value| value.exp())
            .collect::<Vec<_>>();
        let sum = data_exp.iter().sum::<f32>();
        let data = data_exp.into_iter().map(|value| value / sum).collect();

        Matrix {
            rows: self.rows,
            columns: self.columns,
            data,
        }
    }

    pub fn cross_entropy(p: &Self, q: &Self) -> Option<Self> {
        (p.rows == q.rows && p.columns == q.columns).then(|| Matrix {
            rows: p.rows,
            columns: p.columns,
            data: p
                .data
                .iter()
                .zip(q.data.iter())
                .map(|(&a, &b)| match a {
                    0.0 => 0.0,
                    _ => a * -b.ln(),
                })
                .collect(),
        })
    }

    pub fn relu_add_grad(&self) -> Self {
        todo!()
    }

    pub fn softmax_add_grad(&self) -> Self {
        todo!()
    }

    pub fn cross_entropy_add_grad(p: &Self, q: &Self) -> Self {
        todo!()
    }

    pub fn draw_ascii(&self) -> String {
        self.data
            .chunks(self.columns)
            .flat_map(|row| {
                row.iter()
                    .map(|&value| match value {
                        ..0.2 => ' ',
                        0.2..0.4 => '░',
                        0.4..0.6 => '▒',
                        0.6..0.8 => '▓',
                        0.8.. => '█',
                        _ => 'x',
                    })
                    .chain("\n".chars())
            })
            .collect()
    }
}

impl Add for &Matrix {
    type Output = Option<Matrix>;

    fn add(self, rhs: Self) -> Self::Output {
        (self.rows == rhs.rows && self.columns == rhs.columns).then(|| Matrix {
            rows: self.rows,
            columns: self.columns,
            data: self
                .data
                .iter()
                .zip(rhs.data.iter())
                .map(|(&lhs, &rhs)| lhs + rhs)
                .collect(),
        })
    }
}

impl Sub for &Matrix {
    type Output = Option<Matrix>;

    fn sub(self, rhs: Self) -> Self::Output {
        (self.rows == rhs.rows && self.columns == rhs.columns).then(|| Matrix {
            rows: self.rows,
            columns: self.columns,
            data: self
                .data
                .iter()
                .zip(rhs.data.iter())
                .map(|(&lhs, &rhs)| lhs - rhs)
                .collect(),
        })
    }
}

impl Mul for &Matrix {
    type Output = Option<Matrix>;

    // TODO: rewrite functionally
    fn mul(self, rhs: Self) -> Self::Output {
        if self.columns != rhs.rows {
            return None;
        }

        let mut result = Matrix::new(self.rows, rhs.columns);

        for i in 0..result.rows {
            for k in 0..self.columns {
                for j in 0..result.columns {
                    result.data[j + i * result.columns] +=
                        self.data[k + i * self.columns] * rhs.data[j + k * rhs.columns]
                }
            }
        }

        Some(result)
    }
}
