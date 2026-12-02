from flask import Flask, render_template, request, jsonify
import os
import time
import numpy as np
from PIL import Image
from werkzeug.utils import secure_filename
from flask_mail import Mail, Message
from ai_edge_litert.interpreter import Interpreter

app = Flask(__name__)

app.config['MAIL_SERVER'] = 'smtp.gmail.com'
app.config['MAIL_PORT'] = 587
app.config['MAIL_USE_TLS'] = True
app.config['MAIL_USERNAME'] = os.environ.get('MAIL_USERNAME', '')
app.config['MAIL_PASSWORD'] = os.environ.get('MAIL_PASSWORD', '')
mail = Mail(app)

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

print("Model load ho raha hai...")
try:
    interpreter = Interpreter(model_path='model.tflite')
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    print("Model successfully load ho gaya!")
except Exception as e:
    print(f"Model load nahi hua: {e}")
    interpreter = None


@app.route('/')
def home():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/how-it-works')
@app.route('/how')
def how_it_works():
    return render_template('how_it_works.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')


@app.route('/send-email', methods=['POST'])
def send_email():
    name = request.form.get('name')
    user_email = request.form.get('email')
    message_text = request.form.get('message')
    try:
        msg = Message(
            subject=f"New Message from {name}",
            sender=app.config['MAIL_USERNAME'],
            recipients=[app.config['MAIL_USERNAME']],
            reply_to=user_email
        )
        msg.body = f"Name: {name}\nEmail: {user_email}\n\nMessage:\n{message_text}"
        mail.send(msg)
        return jsonify({'success': 'Message sent successfully!'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/analyze', methods=['POST'])
def analyze():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No image selected'}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    start_time = time.time()

    try:
        if interpreter is None:
            return jsonify({'error': 'Model server par load nahi hai.'}), 500

        img = Image.open(filepath).convert('RGB').resize((224, 224))
        arr = np.asarray(img, dtype=np.float32)
        arr = arr / 127.5 - 1.0
        arr = np.expand_dims(arr, axis=0)

        interpreter.set_tensor(input_details[0]['index'], arr)
        interpreter.invoke()
        prediction = float(interpreter.get_tensor(output_details[0]['index'])[0][0])

        if prediction < 0.5:
            is_ai = True
            confidence = (1 - prediction) * 100
        else:
            is_ai = False
            confidence = prediction * 100

        analysis_time = round(time.time() - start_time, 2)
        return jsonify({
            'is_ai': is_ai,
            'is_uncertain': False,
            'confidence': round(confidence, 2),
            'analysis_time': f"{analysis_time}s"
        })
    except Exception as e:
        print(f"Error aaya: {e}")
        return jsonify({'error': str(e)}), 500
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
