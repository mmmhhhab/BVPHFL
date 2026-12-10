use halo2curves::bn256::Fr;
use proxyzk::utils::lookup::ReluTable;

#[test]
fn relu_table_basic_range() {
    let table = ReluTable::new((-4..=4), 1);
    // Negative values should map to zero
    for x in -4..=0 {
        let out = table.evaluate_int(x).expect("lookup exists");
        assert_eq!(out, table.evaluate_int(0).unwrap());
    }
    // Positive values should match themselves
    for x in 0..=4 {
        let out = table.evaluate_int(x).expect("lookup exists");
        assert_eq!(out, Fr::from(x as u64));
    }
}

#[test]
fn relu_table_with_scale() {
    // scale = 10 -> actual stored value = x * 10
    let table = ReluTable::new((-2..=2), 10);
    let neg = table.evaluate_int(-1).unwrap();
    assert_eq!(neg, table.evaluate_int(0).unwrap());
    let pos = table.evaluate_int(2).unwrap();
    assert_eq!(pos, Fr::from(20u64));
}
