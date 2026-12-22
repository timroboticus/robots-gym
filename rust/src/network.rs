//! Networks that were trained elsewhere, as the programs of robots run them.

use std::collections::VecDeque;

/// Little-endian numbers, as `robots_gym.get` writes them.
struct Numbers<'a>(&'a [u8]);

impl Numbers<'_> {
    fn u32(&mut self) -> Result<u32, String> {
        let (head, rest) = self.0.split_first_chunk().ok_or("the file is cut off")?;
        self.0 = rest;
        Ok(u32::from_le_bytes(*head))
    }

    fn f32s(&mut self, count: usize) -> Result<Vec<f32>, String> {
        let read = |_| self.u32().map(f32::from_bits);
        (0..count).map(read).collect()
    }
}

#[derive(Clone)]
struct Layer {
    /// One row per output.
    weights: Vec<f32>,
    biases: Vec<f32>,
}

/// A fully connected network with ELU between its layers.
#[derive(Clone)]
pub struct Network(Vec<Layer>);

impl Network {
    pub fn load(file: &[u8], inputs: usize, outputs: usize) -> Result<Self, String> {
        let mut numbers = Numbers(file);
        let mut width = inputs;
        let mut layers = Vec::new();
        for _ in 0..numbers.u32()? {
            let (rows, columns) = (numbers.u32()? as usize, numbers.u32()? as usize);
            if columns != width {
                return Err(format!("a layer has {columns} inputs instead of {width}"));
            }
            layers.push(Layer {
                weights: numbers.f32s(rows * columns)?,
                biases: numbers.f32s(rows)?,
            });
            width = rows;
        }
        if width != outputs {
            return Err(format!("it has {width} outputs, for {outputs} joints"));
        }
        Ok(Self(layers))
    }

    pub fn run(&self, mut values: Vec<f32>) -> Vec<f32> {
        for (i, layer) in self.0.iter().enumerate() {
            if i > 0 {
                values.iter_mut().for_each(|v| {
                    if *v < 0.0 {
                        *v = v.exp_m1();
                    }
                });
            }
            let rows = layer.weights.chunks_exact(values.len());
            values = rows
                .zip(&layer.biases)
                .map(|(row, bias)| bias + row.iter().zip(&values).map(|(w, v)| w * v).sum::<f32>())
                .collect();
        }
        values
    }

    pub fn macs(&self) -> f64 {
        self.0.iter().map(|l| l.weights.len() as f64).sum()
    }
}

/// The last `count` rows after adding `row`, oldest first. The first one stands in for what was
/// before it.
pub fn remember(frames: &mut VecDeque<Vec<f32>>, row: Vec<f32>, count: usize) -> Vec<f32> {
    if frames.is_empty() {
        frames.resize(count, row.clone());
    }
    frames.pop_front();
    frames.push_back(row);
    frames.iter().flatten().copied().collect()
}
