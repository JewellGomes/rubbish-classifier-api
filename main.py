from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import numpy as np
import io
import base64
import os

app = Flask(__name__)
CORS(app)

CATEGORY_MULTIPLIERS = {
    "plastic": 0.02,
    "metal": 0.03,
    "glass": 0.015,
    "paper": 0.01,
    "organic": 0.005,
    "unknown": 0.0,
    "hazardous": 0.0
}

def analyze_image_content(image):
    """Real image analysis that examines actual image content"""
    try:
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        image.thumbnail((224, 224), Image.Resampling.LANCZOS)
        img_array = np.array(image)
        
        # Extract comprehensive image features
        features = {}
        
        # Color analysis
        features['avg_red'] = np.mean(img_array[:,:,0])
        features['avg_green'] = np.mean(img_array[:,:,1])
        features['avg_blue'] = np.mean(img_array[:,:,2])
        
        # Color distribution
        total_color = features['avg_red'] + features['avg_green'] + features['avg_blue']
        if total_color > 0:
            features['red_ratio'] = features['avg_red'] / total_color
            features['green_ratio'] = features['avg_green'] / total_color
            features['blue_ratio'] = features['avg_blue'] / total_color
        else:
            features['red_ratio'] = features['green_ratio'] = features['blue_ratio'] = 0.33
        
        # Brightness and contrast analysis
        gray = np.dot(img_array, [0.299, 0.587, 0.114])
        features['brightness'] = np.mean(gray)
        features['contrast'] = np.std(gray)
        
        # Texture analysis
        edges_h = np.abs(np.diff(gray, axis=0)).mean()
        edges_v = np.abs(np.diff(gray, axis=1)).mean()
        features['texture_complexity'] = (edges_h + edges_v) / 2
        
        # Color variance
        features['color_variance'] = np.var(img_array)
        
        # Saturation analysis
        hsv_array = np.array(image.convert('HSV'))
        features['avg_saturation'] = np.mean(hsv_array[:,:,1])
        
        return features
        
    except Exception as e:
        print(f"Error in image analysis: {e}")
        return None

def classify_material(features):
    """Classify material based on comprehensive image analysis"""
    if not features:
        return "unknown", 0.5
    
    category = "unknown"
    confidence = 0.5
    
    # PLASTIC: Often colorful, smooth surfaces, moderate brightness
    plastic_score = 0
    if features['blue_ratio'] > 0.35:
        plastic_score += 0.3
    if 80 < features['brightness'] < 180:
        plastic_score += 0.2
    if features['texture_complexity'] < 15:
        plastic_score += 0.2
    if features['avg_saturation'] > 100:
        plastic_score += 0.15
    if features['color_variance'] < 3000:
        plastic_score += 0.15
    
    # METAL: Dark, high contrast, low color variance
    metal_score = 0
    if features['brightness'] < 90:
        metal_score += 0.25
    if features['contrast'] > 50:
        metal_score += 0.25
    if features['color_variance'] < 2000:
        metal_score += 0.2
    if features['texture_complexity'] > 20:
        metal_score += 0.15
    if features['avg_saturation'] < 50:
        metal_score += 0.15
    
    # GLASS: Transparent/translucent, moderate brightness
    glass_score = 0
    if 90 < features['brightness'] < 150:
        glass_score += 0.25
    if features['green_ratio'] > 0.3:
        glass_score += 0.2
    if features['avg_saturation'] < 80:
        glass_score += 0.2
    if features['texture_complexity'] < 12:
        glass_score += 0.2
    if 2000 < features['color_variance'] < 4000:
        glass_score += 0.15
    
    # PAPER: Bright, low contrast, high brightness
    paper_score = 0
    if features['brightness'] > 160:
        paper_score += 0.3
    if features['contrast'] < 40:
        paper_score += 0.25
    if features['avg_saturation'] < 60:
        paper_score += 0.2
    if features['texture_complexity'] < 10:
        paper_score += 0.15
    if features['color_variance'] < 2500:
        paper_score += 0.1
    
    # ORGANIC: Green dominant, varied texture
    organic_score = 0
    if features['green_ratio'] > 0.4:
        organic_score += 0.3
    if features['texture_complexity'] > 15:
        organic_score += 0.2
    if 100 < features['brightness'] < 160:
        organic_score += 0.2
    if features['color_variance'] > 3000:
        organic_score += 0.15
    if 60 < features['avg_saturation'] < 120:
        organic_score += 0.15
    
    # HAZARDOUS: Red dominant, warning colors
    hazardous_score = 0
    if features['red_ratio'] > 0.4:
        hazardous_score += 0.4
    if features['avg_saturation'] > 120:
        hazardous_score += 0.3
    if features['brightness'] < 120:
        hazardous_score += 0.2
    
    # Determine best match
    scores = {
        "plastic": plastic_score,
        "metal": metal_score,
        "glass": glass_score,
        "paper": paper_score,
        "organic": organic_score,
        "hazardous": hazardous_score
    }
    
    best_category = max(scores, key=scores.get)
    best_score = scores[best_category]
    
    if best_score > 0.6:
        category = best_category
        confidence = min(0.95, 0.6 + best_score * 0.4)
    elif best_score > 0.4:
        category = best_category
        confidence = 0.5 + best_score * 0.3
    else:
        category = "unknown"
        confidence = 0.5
    
    return category, confidence

@app.route('/')
def root():
    return jsonify({
        "message": "Real Rubbish Classification API - Analyzes Actual Image Content",
        "status": "working",
        "categories": CATEGORY_MULTIPLIERS,
        "version": "2.0.0",
        "features": ["color_analysis", "texture_detection", "brightness_analysis", "material_classification"]
    })

@app.route('/classify-base64', methods=['POST'])
def classify_base64():
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({"error": "No image data provided"}), 400
        
        print("Received image for classification...")
        
        # Decode base64 image
        image_data = base64.b64decode(data['image'])
        image = Image.open(io.BytesIO(image_data))
        
        print(f"Image size: {image.width}x{image.height}, mode: {image.mode}")
        
        # Analyze actual image content
        features = analyze_image_content(image)
        if not features:
            raise Exception("Failed to analyze image content")
        
        # Classify based on real image analysis
        category, confidence = classify_material(features)
        multiplier = CATEGORY_MULTIPLIERS.get(category, 0.0)
        
        result = {
            "success": True,
            "category": category,
            "confidence": round(confidence, 3),
            "multiplier": multiplier,
            "image_size": f"{image.width}x{image.height}",
            "analysis": {
                "brightness": round(features['brightness'], 2),
                "contrast": round(features['contrast'], 2),
                "texture_complexity": round(features['texture_complexity'], 2),
                "color_dominance": {
                    "red": round(features['red_ratio'], 3),
                    "green": round(features['green_ratio'], 3),
                    "blue": round(features['blue_ratio'], 3)
                },
                "saturation": round(features['avg_saturation'], 2)
            }
        }
        
        print(f"Classification result: {category} ({confidence:.3f})")
        return jsonify(result)
        
    except Exception as e:
        print(f"Classification error: {e}")
        return jsonify({
            "success": False,
            "category": "unknown",
            "confidence": 0.5,
            "multiplier": 0.0,
            "error": str(e)
        }), 500

@app.route('/health')
def health_check():
    return jsonify({"status": "healthy", "categories": len(CATEGORY_MULTIPLIERS)})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 10000))
    print(f"Starting Real Rubbish Classification API on port {port}")
    app.run(host='0.0.0.0', port=port, debug=False)