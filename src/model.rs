use std::convert::identity;
use std::iter::IntoIterator;
use rand::RngExt;

fn random() -> f16 {
    rand::random_range(0.0..=1.0) as f16
}

// TODO: make fields private
// TODO: use matrix multiplications
#[derive(Clone, Debug)]
pub struct Model {
    pub input_biases: Vec<f16>,
    pub layers: Vec<(
        Vec<(
            Vec<f16>, // weights
            f16, // bias
        )>,
        fn(f16) -> f16, // activation function
    )>
}

impl Model {
    pub fn new(input_size: usize, layers: impl IntoIterator<Item=(usize, fn(f16) -> f16)>) -> Model {
        Model {
            input_biases: (0..input_size)
                .map(|_| random())
                .collect(),
            layers: [(input_size, identity::<f16> as fn(f16) -> f16)]
                .into_iter()
                .chain(layers.into_iter())
                .map_windows(|[(lhs, _), (rhs, activation_function)]| (
                    (0..*rhs)
                        .map(|_| ((0..*lhs).map(|_| random()).collect(), random()))
                        .collect(),
                    *activation_function,
                ))
                .collect(),
        }
    }

    // infer or predict?
    // TODO: return Err when passing array of wrong size
    pub fn infer(&self, input: &[f16]) -> Result<Vec<f16>, ()> {
        let mut result = input
            .into_iter()
            .enumerate()
            .map(|(idx, amp)| amp + self.input_biases[idx])
            .collect::<Vec<_>>();
        for (neurons, af) in self.layers.iter() {
            result = neurons.into_iter()
                .map(|(synapses, bias)| {
                    let sum = synapses.into_iter()
                        .enumerate()
                        .map(|(prev_idx, weight)| result[prev_idx] * weight)
                        .sum::<f16>() + bias;
                    af(sum)
                })
                .collect();
        }
        Ok(result)
    }

    pub fn evaluate(&self, dataset: &[(Vec<f16>, Vec<f16>)]) -> f32 {
        let sum = dataset.iter()
            .map(|(input, output)| {
                self.infer(input)
                    .unwrap()
                    .into_iter()
                    .zip(output.into_iter())
                    .map(|(result, gt)| (result - gt) as f32 * (result - gt) as f32)
                    .sum::<f32>()
            })
            .sum::<f32>();
        sum / dataset.len() as f32
    }

    pub fn transmute(&self) -> Self {
        let mut result = self.clone();
        let layer = rand::random_range(0..=result.layers.len());
        if layer == result.layers.len() {
            let range = 0..result.input_biases.len();
            result.input_biases[rand::random_range(range)] += (random() - 0.5);
        } else {
            let idx = rand::random_range(0..result.layers.len());
            let layer = &mut result.layers[idx].0;
            let idx = rand::random_range(0..layer.len());
            let neuron = &mut layer[idx];
            let synapse = rand::random_range(0..=neuron.0.len());
            if synapse == neuron.0.len() {
                neuron.1 += (random() - 0.5);
            } else {
                neuron.0[synapse] += (random() - 0.5);
            }
        }
        result
    }
}