import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
import os

# Try to import torch, but don't fail if it's not available
try:
    import torch
    TORCH_AVAILABLE = True
except Exception as e:
    print(f"PyTorch not available: {e}")
    TORCH_AVAILABLE = False
    torch = None

class ImageTransformer:
    def __init__(self):
        """
        Initialize the Image Transformer with AI models.
        Falls back to traditional CV methods if models aren't available.
        """
        # Style mappings
        self.styles = {
            'cartoon': self.cartoon_style,
            'comic': self.comic_style,
            'anime': self.anime_style,
            'pencil': self.pencil_sketch_style,
            'oil': self.oil_paint_style
        }
        
        # Initialize AI models
        self.sd_pipe = None
        self.anime_model = None
        self.use_ai_models = False
        self.device = None
        
        if TORCH_AVAILABLE:
            try:
                self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                print(f"Using device: {self.device}")
                self._load_models()
            except Exception as e:
                print(f"Warning: Could not load AI models: {e}")
                print("Falling back to traditional computer vision methods")
                self.use_ai_models = False
        else:
            print("PyTorch not available. Using traditional computer vision methods.")
            print("For AI-powered transformations, install PyTorch: pip install torch torchvision")
    
    def _load_models(self):
        """Load AI models for transformation"""
        if not TORCH_AVAILABLE:
            return
            
        try:
            # Load Stable Diffusion for cartoon and comic styles
            from diffusers import StableDiffusionImg2ImgPipeline
            print("Loading Stable Diffusion model (this may take a few minutes on first run)...")
            self.sd_pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                safety_checker=None
            )
            self.sd_pipe = self.sd_pipe.to(self.device)
            self.use_ai_models = True
            print("Stable Diffusion loaded successfully! AI transformations enabled.")
        except Exception as e:
            print(f"Could not load Stable Diffusion: {e}")
            print("Using traditional CV methods instead.")
            self.sd_pipe = None
            self.use_ai_models = False
    
    def transform_image(self, input_path, output_path, style):
        """
        Main transformation method that routes to appropriate style function.
        """
        if style not in self.styles:
            raise ValueError(f"Style '{style}' not supported")
        
        # Load image
        img = cv2.imread(input_path)
        if img is None:
            raise ValueError("Could not load image")
        
        # Apply transformation
        transformed = self.styles[style](img)
        
        # Save result
        cv2.imwrite(output_path, transformed)
        return output_path
    
    def anime_style(self, img):
        """
        Anime style using AnimeGAN-like transformation.
        Falls back to CV methods if model not available.
        """
        if self.use_ai_models and self.sd_pipe:
            return self._anime_style_ai(img)
        else:
            return self._anime_style_cv(img)
    
    def _anime_style_ai(self, img):
        """Anime style using Stable Diffusion"""
        try:
            # Convert OpenCV BGR to PIL RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)
            
            # Resize if too large
            max_size = 768
            if max(pil_img.size) > max_size:
                ratio = max_size / max(pil_img.size)
                new_size = (int(pil_img.size[0] * ratio), int(pil_img.size[1] * ratio))
                pil_img = pil_img.resize(new_size, Image.Resampling.LANCZOS)
            
            # Generate anime style
            prompt = "anime style, high quality anime art, vibrant colors, clean lines, studio ghibli style"
            result = self.sd_pipe(
                prompt=prompt,
                image=pil_img,
                strength=0.75,
                guidance_scale=7.5,
                num_inference_steps=30
            ).images[0]
            
            # Convert back to OpenCV format
            result_np = np.array(result)
            return cv2.cvtColor(result_np, cv2.COLOR_RGB2BGR)
        except Exception as e:
            print(f"AI anime style failed: {e}, using CV method")
            return self._anime_style_cv(img)
    
    def _anime_style_cv(self, img):
        """Anime style using computer vision (fallback)"""
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Heavy bilateral filtering for smooth anime look
        for _ in range(3):
            img_rgb = cv2.bilateralFilter(img_rgb, 9, 90, 90)
        
        # Convert to PIL for enhancements
        pil_img = Image.fromarray(img_rgb)
        
        # Increase saturation
        enhancer = ImageEnhance.Color(pil_img)
        pil_img = enhancer.enhance(1.8)
        
        # Slightly increase brightness
        enhancer = ImageEnhance.Brightness(pil_img)
        pil_img = enhancer.enhance(1.1)
        
        # Sharpen
        pil_img = pil_img.filter(ImageFilter.SHARPEN)
        
        result = np.array(pil_img)
        
        # Add subtle edges
        gray = cv2.cvtColor(result, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 30, 100)
        edges = cv2.dilate(edges, np.ones((1,1), np.uint8), iterations=1)
        edges_inv = cv2.bitwise_not(edges)
        edges_rgb = cv2.cvtColor(edges_inv, cv2.COLOR_GRAY2RGB)
        
        anime = cv2.bitwise_and(result, edges_rgb)
        
        return cv2.cvtColor(anime, cv2.COLOR_RGB2BGR)
    
    def cartoon_style(self, img):
        """
        Cartoon style using CartoonGAN-like transformation via Stable Diffusion.
        Falls back to CV methods if model not available.
        """
        if self.use_ai_models and self.sd_pipe:
            return self._cartoon_style_ai(img)
        else:
            return self._cartoon_style_cv(img)
    
    def _cartoon_style_ai(self, img):
        """Cartoon style using Stable Diffusion"""
        try:
            # Convert OpenCV BGR to PIL RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)
            
            # Resize if too large
            max_size = 768
            if max(pil_img.size) > max_size:
                ratio = max_size / max(pil_img.size)
                new_size = (int(pil_img.size[0] * ratio), int(pil_img.size[1] * ratio))
                pil_img = pil_img.resize(new_size, Image.Resampling.LANCZOS)
            
            # Generate cartoon style
            prompt = "cartoon style, pixar style, disney animation, vibrant colors, smooth shading, 3d cartoon"
            result = self.sd_pipe(
                prompt=prompt,
                image=pil_img,
                strength=0.7,
                guidance_scale=7.5,
                num_inference_steps=30
            ).images[0]
            
            # Convert back to OpenCV format
            result_np = np.array(result)
            return cv2.cvtColor(result_np, cv2.COLOR_RGB2BGR)
        except Exception as e:
            print(f"AI cartoon style failed: {e}, using CV method")
            return self._cartoon_style_cv(img)
    
    def _cartoon_style_cv(self, img):
        """Cartoon style using computer vision (fallback)"""
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Apply bilateral filter for smoothing while preserving edges
        for _ in range(2):
            img_rgb = cv2.bilateralFilter(img_rgb, 9, 75, 75)
        
        # Convert to grayscale for edge detection
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        img_blur = cv2.medianBlur(img_gray, 7)
        
        # Detect edges
        edges = cv2.adaptiveThreshold(img_blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, 
                                      cv2.THRESH_BINARY, 9, 2)
        
        # Convert edges to RGB
        edges_rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
        
        # Combine edges with smoothed image
        cartoon = cv2.bitwise_and(img_rgb, edges_rgb)
        
        # Enhance colors
        pil_img = Image.fromarray(cartoon)
        enhancer = ImageEnhance.Color(pil_img)
        pil_img = enhancer.enhance(1.5)
        enhancer = ImageEnhance.Contrast(pil_img)
        pil_img = enhancer.enhance(1.2)
        
        result = np.array(pil_img)
        return cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
    
    def comic_style(self, img):
        """
        Comic book style using Neural Style Transfer via Stable Diffusion.
        Falls back to CV methods if model not available.
        """
        if self.use_ai_models and self.sd_pipe:
            return self._comic_style_ai(img)
        else:
            return self._comic_style_cv(img)
    
    def _comic_style_ai(self, img):
        """Comic style using Stable Diffusion"""
        try:
            # Convert OpenCV BGR to PIL RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)
            
            # Resize if too large
            max_size = 768
            if max(pil_img.size) > max_size:
                ratio = max_size / max(pil_img.size)
                new_size = (int(pil_img.size[0] * ratio), int(pil_img.size[1] * ratio))
                pil_img = pil_img.resize(new_size, Image.Resampling.LANCZOS)
            
            # Generate comic style
            prompt = "comic book style, bold lines, halftone dots, pop art, graphic novel, strong outlines"
            result = self.sd_pipe(
                prompt=prompt,
                image=pil_img,
                strength=0.75,
                guidance_scale=8.0,
                num_inference_steps=30
            ).images[0]
            
            # Convert back to OpenCV format
            result_np = np.array(result)
            return cv2.cvtColor(result_np, cv2.COLOR_RGB2BGR)
        except Exception as e:
            print(f"AI comic style failed: {e}, using CV method")
            return self._comic_style_cv(img)
    
    def _comic_style_cv(self, img):
        """Comic style using computer vision (fallback)"""
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Apply bilateral filter
        bilateral = cv2.bilateralFilter(img_rgb, 9, 75, 75)
        
        # Convert to PIL for posterization
        pil_img = Image.fromarray(bilateral)
        
        # Posterize (reduce colors)
        from PIL import ImageOps
        pil_img = ImageOps.posterize(pil_img, 4)
        
        # Enhance contrast
        enhancer = ImageEnhance.Contrast(pil_img)
        pil_img = enhancer.enhance(1.5)
        
        # Back to numpy
        posterized = np.array(pil_img)
        
        # Detect strong edges
        gray = cv2.cvtColor(posterized, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edges = cv2.dilate(edges, np.ones((2,2), np.uint8), iterations=1)
        
        # Invert edges (black lines on white)
        edges_inv = cv2.bitwise_not(edges)
        edges_rgb = cv2.cvtColor(edges_inv, cv2.COLOR_GRAY2RGB)
        
        # Combine
        comic = cv2.bitwise_and(posterized, edges_rgb)
        
        return cv2.cvtColor(comic, cv2.COLOR_RGB2BGR)
    
    def pencil_sketch_style(self, img):
        """
        Pencil sketch style using dodging and burning technique.
        """
        # Convert to grayscale
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Invert the image
        img_gray_inv = 255 - img_gray
        
        # Apply Gaussian blur
        img_blur = cv2.GaussianBlur(img_gray_inv, (21, 21), 0)
        
        # Invert blurred image
        img_blur_inv = 255 - img_blur
        
        # Dodge blend (divide)
        sketch = cv2.divide(img_gray, img_blur_inv, scale=256.0)
        
        # Enhance contrast
        sketch = cv2.equalizeHist(sketch)
        
        # Convert to RGB
        sketch_rgb = cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)
        
        return sketch_rgb
    
    def oil_paint_style(self, img):
        """
        Oil painting style using various filters.
        """
        # Convert to RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Apply bilateral filter multiple times
        for _ in range(5):
            img_rgb = cv2.bilateralFilter(img_rgb, 9, 80, 80)
        
        # Convert to PIL
        pil_img = Image.fromarray(img_rgb)
        
        # Apply edge enhance filter
        pil_img = pil_img.filter(ImageFilter.EDGE_ENHANCE)
        
        # Increase color saturation
        enhancer = ImageEnhance.Color(pil_img)
        pil_img = enhancer.enhance(1.5)
        
        # Increase contrast
        enhancer = ImageEnhance.Contrast(pil_img)
        pil_img = enhancer.enhance(1.3)
        
        # Apply texture
        result = np.array(pil_img)
        
        # Add slight noise for texture
        noise = np.random.normal(0, 3, result.shape).astype(np.uint8)
        result = cv2.add(result, noise)
        
        return cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
