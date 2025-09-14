from flask import Flask, request, render_template, redirect, url_for, session
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image
import io
import os
from datetime import datetime
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = 'your_secret_key'  # Needed for session

# Setup upload folder
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load model
model = load_model('best_model.h5')
class_names = ['Glioma', 'Meningioma', 'Pituitary', 'No Tumor']

def preprocess_image(image, target_size=(150, 150)):
    """Preprocess uploaded image for prediction."""
    image = image.resize(target_size)
    image = img_to_array(image)
    image = image / 255.0
    image = np.expand_dims(image, axis=0)
    return image

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get user form inputs
        name = request.form['name']
        email = request.form['email']
        phone = request.form['phone']
        message = request.form.get('message', '')

        # Handle uploaded file
        file = request.files['file']
        if file.filename == '':
            return render_template('index.html', prediction="No file selected", confidence=None)

        # Secure and save file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Preprocess image and predict
        image = Image.open(filepath).convert('RGB')
        processed_image = preprocess_image(image)
        prediction = model.predict(processed_image)[0]
        predicted_index = np.argmax(prediction)
        predicted_class = class_names[predicted_index]
        confidence = round(float(prediction[predicted_index]) * 100, 2)

        # Save result to session
        session['report'] = {
            'name': name,
            'email': email,
            'phone': phone,
            'message': message,
            'prediction': predicted_class,
            'confidence': confidence,
            'date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'image_url': url_for('static', filename=f'uploads/{filename}')
        }

        return redirect(url_for('report'))

    except Exception as e:
        return render_template('index.html', prediction=f"Error: {str(e)}", confidence=None)

@app.route('/report')
def report():
    data = session.get('report', {})
    return render_template('report.html', **data)

if __name__ == '__main__':
    app.run(debug=True)
