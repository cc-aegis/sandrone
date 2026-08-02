#![feature(vec_into_chunks)]

use std::ops::Index;
use crate::math::Matrix;

mod math;

fn main() {
    let train_images = Matrix::load(28, 28, "dataset/train_images.mat").unwrap();
    let test_images = Matrix::load(28, 28, "dataset/test_images.mat").unwrap();

    let train_labels = Matrix::load(1, 1, "dataset/train_labels.mat").unwrap();
    let train_labels = Matrix::load(1, 1, "dataset/test_labels.mat").unwrap();

    test_images.iter().map(Matrix::draw_ascii).zip(train_labels.iter()).for_each(|(matrix, label)| println!("{matrix} {}", label.one_hot(10).unwrap().draw_ascii()));
}