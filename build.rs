use burn_onnx::ModelGen;

fn main() {
    ModelGen::new()
        .input("./ch_PP-OCRv4_det_infer.onnx")
        .out_dir("model/")
        .run_from_script();
}