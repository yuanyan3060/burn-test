import numpy as np
import onnxruntime as ort
from PIL import Image

class DBPreProcessor:
    def __init__(self):
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def preprocess(self, image_path):
        img = Image.open(image_path).convert('RGB')
        width, height = img.size
        h, w = height, width

        img_np = np.array(img, dtype=np.float32) / 255.0

        img_np = (img_np - self.mean) / self.std

        img_np = img_np.transpose(2, 0, 1) 
        img_np = np.expand_dims(img_np, axis=0)

        return img_np, h, w

    def postprocess(self, output_tensor, h, w):
        prob_map = 1.0 / (1.0 + np.exp(-output_tensor))

        prob_map = prob_map[0, 0, :h, :w]

        prob_map = np.clip(prob_map * 255, 0, 255).astype(np.uint8)
        gray_img = Image.fromarray(prob_map, mode='L')
        return gray_img


def main():
    model_path = "ch_PP-OCRv4_det_infer.onnx"
    image_path = "image.png"
    output_path = "output_prob_map_py.png"

    session = ort.InferenceSession(model_path)

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    processor = DBPreProcessor()
    input_tensor, h, w = processor.preprocess(image_path)

    outputs = session.run([output_name], {input_name: input_tensor})
    output_tensor = outputs[0]

    result_mask = processor.postprocess(output_tensor, h, w)
    result_mask.save(output_path)
    print(f"save image {output_path}")


if __name__ == "__main__":
    main()