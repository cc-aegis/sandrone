#![feature(f16)]
#![feature(iter_map_windows)]

use crate::activation_functions::{fast_sigmoid, relu, linear};
use crate::model::Model;

mod model;
mod activation_functions;

// TODO: implement back propagation
// TODO: run code on GPU
// TODO: don't treat input layer separately

fn main() {
    let test_cases = [
        (vec![0.0, 0.0], vec![0.0]),
        (vec![0.0, 1.0], vec![1.0]),
        (vec![1.0, 0.0], vec![1.0]),
        (vec![0.0, 0.0], vec![0.0]),
    ];

    let mut xor = Model::new(2, [
        (2, relu as fn(f16) -> f16),
        (1, relu),
    ]);

    let mut loss = f32::MAX;
    let mut generation = 0;

    while loss >= 0.001 {
        let transmuted = xor.transmute();
        let new_loss = transmuted.evaluate(&test_cases);
        if new_loss < loss {
            xor = transmuted;
            loss = new_loss;
            generation += 1;
            println!("{generation}: loss={loss}");
        }
    }

    for (inputs, expected) in test_cases {
        println!("out: {:?} \texpected: {:?}", xor.infer(&inputs).unwrap(), expected);
    }
}
