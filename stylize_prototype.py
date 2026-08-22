import torch
from PIL import Image
from diffusers import (
    ControlNetModel,
    StableDiffusionControlNetImg2ImgPipeline,
    DPMSolverMultistepScheduler,
)
from controlnet_aux import MidasDetector  # depth; swap for CannyDetector if preferred

# 1. Base model MUST match what your LoRA was trained on (SD1.5 vs SDXL)
controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-depth", torch_dtype=torch.float16
)
pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    controlnet=controlnet,
    torch_dtype=torch.float16,
    safety_checker=None,
).to("cuda")
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

# 2. Load your trained cubist LoRA into the UNet
pipe.load_lora_weights("./output_sdxl_lora/final", weight_name="adapter_model.safetensors")

# 3. Prepare inputs
photo = Image.open("/home/russ/Downloads/GQV5TTR76YI6RFQBTHKUNPXYAY.jpg").convert("RGB").resize((512, 512))
depth_map = MidasDetector.from_pretrained("lllyasviel/Annotators")(photo)

# 4. One call = the whole pipeline
result = pipe(
    prompt="cubist painting, fragmented geometric planes, multiple viewpoints, ochre and umber palette, <your_trigger_word>",
    negative_prompt="photorealistic, blurry, smooth gradients, watermark",
    image=photo,                    # img2img init
    control_image=depth_map,        # ControlNet conditioning
    strength=0.65,                  # how much to transform
    num_inference_steps=30,
    guidance_scale=7.5,
    controlnet_conditioning_scale=0.7,  # structure lock strength
    cross_attention_kwargs={"scale": 0.8},  # LoRA intensity
).images[0]
result.save("cubist_output.png")