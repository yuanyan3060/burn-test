use burn::backend::wgpu::{Wgpu, WgpuDevice};
use burn::tensor::{Shape, Tensor, TensorData, activation::sigmoid, backend::Backend};
use image::{DynamicImage, GenericImageView, GrayImage, Luma};

pub mod det {
    include!(concat!(env!("OUT_DIR"), "/model/ch_PP-OCRv4_det_infer.rs"));
}

pub struct DBPreProcessor {
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl DBPreProcessor {
    pub fn new() -> Self {
        Self {
            mean: [0.485, 0.456, 0.406],
            std: [0.229, 0.224, 0.225],
        }
    }

    pub fn process<B: Backend>(
        &self,
        device: &B::Device,
        img: DynamicImage,
    ) -> (Tensor<B, 4>, usize, usize) {
        let (width, height) = img.dimensions();
        let h = height as usize;
        let w = width as usize;

        let rgb_data: Vec<f32> = img
            .to_rgb8()
            .into_raw()
            .into_iter()
            .map(|v| v as f32 / 255.0)
            .collect();

        let data = TensorData::new(rgb_data, Shape::new([h, w, 3]));
        let tensor = Tensor::<B, 3>::from_data(data, device);

        let tensor = tensor.permute([2, 0, 1]).unsqueeze::<4>();

        let mean = Tensor::<B, 4>::from_data(
            TensorData::new(self.mean.to_vec(), Shape::new([1, 3, 1, 1])),
            device,
        );
        let std = Tensor::<B, 4>::from_data(
            TensorData::new(self.std.to_vec(), Shape::new([1, 3, 1, 1])),
            device,
        );

        ((tensor - mean) / std, h, w)
    }


    pub fn post<B: Backend>(&self, output: Tensor<B, 4>, h: usize, w: usize) -> GrayImage {
        let prob_map = sigmoid(output);

        let prob_map = prob_map
            .slice([0..1, 0..1, 0..h, 0..w])
            .squeeze::<2>()
            .squeeze::<2>();

        let output_data = prob_map.into_data();
        let output_vec: &[f32] = output_data.as_slice().unwrap();

        let mut prob_image = GrayImage::new(w as u32, h as u32);

        for y in 0..h {
            for x in 0..w {
                let prob = output_vec[y * w + x];
                let val = (prob.clamp(0.0, 1.0) * 255.0) as u8;
                prob_image.put_pixel(x as u32, y as u32, Luma([val]));
            }
        }
        prob_image
    }
}

fn main() {
    let device = WgpuDevice::default();
    let processor = DBPreProcessor::new();

    let img = image::open("image.png").expect("Failed to open image");

    let (input_tensor, h, w) = processor.process::<Wgpu>(&device, img);

    let model = det::Model::<Wgpu>::new(&device);
    let output = model.forward(input_tensor);

    let result_mask = processor.post(output, h, w);
    result_mask
        .save("output_prob_map.png")
        .expect("Failed to save image");
}
