#![feature(f16)]
#![feature(iter_map_windows)]

use crate::activation_functions::{fast_sigmoid, relu, linear};
use crate::model::Model;

mod model;
mod activation_functions;

// TODO: implement back propagation
// TODO: run code on GPU

fn main() {
    let model = Model::new(64, [
        (12, fast_sigmoid as fn(f16) -> f16),
        (8, fast_sigmoid),
        (10, relu),
    ]);

    /*let xor = Model::new([
        (2, linear as fn(f16) -> f16),
        (2, relu),
        (1, relu),
    ]);*/

    let xor = Model {
        input_biases: vec![0.0, 0.0],
        layers: vec![
            (vec![(vec![1.0, -1.0], 0.0), (vec![-1.0, 1.0], 0.0)], relu),
            (vec![(vec![1.0, 1.0], 0.0)], relu),
        ],
    };

    dbg!(xor.infer(&vec![1.0, -1.0]));

    let test_cases = [
        (vec![0.0, 0.0], vec![0.0]),
        (vec![0.0, 1.0], vec![1.0]),
        (vec![1.0, 0.0], vec![1.0]),
        (vec![0.0, 0.0], vec![0.0]),
    ];

    dbg!(xor.evaluate(&test_cases));



    let mut xor_random = Model::new(2, [
        (2, relu as fn(f16) -> f16),
        (1, relu),
    ]);

    let mut loss = f32::MAX;
    let mut generation = 0;

    while loss >= 0.001 {
        let transmuted = xor_random.transmute();
        let new_loss = transmuted.evaluate(&test_cases);
        if new_loss < loss {
            xor_random = transmuted;
            loss = new_loss;
            generation += 1;
            println!("{generation}: loss={loss}");
            // dbg!(&xor_random);
        }
    }

    dbg!(xor_random.infer(&test_cases[0].0));
    dbg!(xor_random.infer(&test_cases[1].0));
    dbg!(xor_random.infer(&test_cases[2].0));
    dbg!(xor_random.infer(&test_cases[3].0));







    let test_cases = [
        (vec![0.1, 0.0], vec![0.2]),
        (vec![0.0, 1.0], vec![0.9]),
        (vec![1.0, 0.2], vec![1.0]),
        (vec![0.3, 0.0], vec![0.6]),
        (vec![0.0, 13.0], vec![0.7]),
        (vec![5.0, 1.0], vec![0.3]),
    ];

    let mut idfk = Model::new(2, [
        (4, fast_sigmoid as fn(f16) -> f16),
        (4, fast_sigmoid as fn(f16) -> f16),
        (1, relu),
    ]);

    let mut loss = f32::MAX;
    let mut generation = 0;

    while loss >= 0.0065 {
        let transmuted = idfk.transmute();
        let new_loss = transmuted.evaluate(&test_cases);
        if new_loss < loss {
            idfk = transmuted;
            loss = new_loss;
            generation += 1;
            println!("{generation}: loss={loss}");
        }
    }

    for (test_case, expected) in &test_cases {
        let _ = dbg!((idfk.infer(test_case), expected));
    }

    for x in 0..20 {
        for y in 0..20 {
            print!("{0:.1}\t", idfk.infer(&[x as f16 * 0.4 - 1.0, y as f16 * 0.4 - 1.0]).unwrap()[0]);
        }
        println!();
    }
}
