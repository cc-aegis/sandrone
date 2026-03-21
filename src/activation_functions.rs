pub fn relu(x: f16) -> f16 {
    match x {
        ..0.0 => 0.0,
        _ => x,
    }
}

pub fn fast_sigmoid(x: f16) -> f16 {
    (0.5 * x) / (1.0 + x.abs()) + 0.5
}

pub fn linear(x: f16) -> f16 {
    x
}