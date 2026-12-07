from flask import Flask, render_template, request, redirect, url_for, session, jsonify, send_file
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import sqlite3
import os
from datetime import datetime
import uuid
from models.transformer import ImageTransformer

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-this-in-production'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'gif'}

# Initialize transformer
transformer = ImageTransformer()

# Database initialization
def init_db():
    conn = sqlite3.connect('database/users.db')
    c = conn.cursor()
    
    # Users table
    c.execute('''CREATE TABLE IF NOT EXISTS users
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  username TEXT UNIQUE NOT NULL,
                  email TEXT UNIQUE NOT NULL,
                  password TEXT NOT NULL,
                  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
    
    # History table
    c.execute('''CREATE TABLE IF NOT EXISTS history
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  user_id INTEGER NOT NULL,
                  original_image TEXT NOT NULL,
                  transformed_image TEXT NOT NULL,
                  style TEXT NOT NULL,
                  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                  FOREIGN KEY (user_id) REFERENCES users (id))''')
    
    conn.commit()
    conn.close()

# Create necessary directories
os.makedirs('database', exist_ok=True)
os.makedirs('static/uploads/original', exist_ok=True)
os.makedirs('static/uploads/transformed', exist_ok=True)
init_db()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def get_db():
    conn = sqlite3.connect('database/users.db')
    conn.row_factory = sqlite3.Row
    return conn

@app.route('/')
def index():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('signin'))

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        
        if not username or not email or not password:
            return jsonify({'success': False, 'message': 'All fields are required'}), 400
        
        conn = get_db()
        c = conn.cursor()
        
        # Check if user exists
        c.execute('SELECT * FROM users WHERE username = ? OR email = ?', (username, email))
        if c.fetchone():
            conn.close()
            return jsonify({'success': False, 'message': 'Username or email already exists'}), 400
        
        # Create user
        hashed_password = generate_password_hash(password)
        c.execute('INSERT INTO users (username, email, password) VALUES (?, ?, ?)',
                  (username, email, hashed_password))
        conn.commit()
        conn.close()
        
        return jsonify({'success': True, 'message': 'Account created successfully'})
    
    return render_template('signup.html')

@app.route('/signin', methods=['GET', 'POST'])
def signin():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        
        if not email or not password:
            return jsonify({'success': False, 'message': 'All fields are required'}), 400
        
        conn = get_db()
        c = conn.cursor()
        c.execute('SELECT * FROM users WHERE email = ?', (email,))
        user = c.fetchone()
        conn.close()
        
        if user and check_password_hash(user['password'], password):
            session['user_id'] = user['id']
            session['username'] = user['username']
            return jsonify({'success': True, 'message': 'Login successful'})
        
        return jsonify({'success': False, 'message': 'Invalid email or password'}), 401
    
    return render_template('signin.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('signin'))

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('signin'))
    
    return render_template('dashboard.html', username=session.get('username'))

@app.route('/payment')
def payment():
    return render_template('payment.html')

@app.route('/transform', methods=['POST'])
def transform():
    if 'user_id' not in session:
        return jsonify({'success': False, 'message': 'Unauthorized'}), 401
    
    if 'image' not in request.files:
        return jsonify({'success': False, 'message': 'No image provided'}), 400
    
    file = request.files['image']
    style = request.form.get('style')
    
    if file.filename == '':
        return jsonify({'success': False, 'message': 'No image selected'}), 400
    
    # Debug: Print filename and extension
    print(f"Uploaded file: {file.filename}")
    if '.' in file.filename:
        ext = file.filename.rsplit('.', 1)[1].lower()
        print(f"File extension: {ext}")
        print(f"Allowed extensions: {app.config['ALLOWED_EXTENSIONS']}")
    
    if not allowed_file(file.filename):
        return jsonify({'success': False, 'message': f'Invalid file type. Please upload JPG, PNG, or GIF images.'}), 400
    
    # Generate unique filenames
    unique_id = str(uuid.uuid4())
    ext = file.filename.rsplit('.', 1)[1].lower()
    original_filename = f"{unique_id}_original.{ext}"
    transformed_filename = f"{unique_id}_transformed.{ext}"
    
    original_path = os.path.join('static/uploads/original', original_filename)
    transformed_path = os.path.join('static/uploads/transformed', transformed_filename)
    
    # Save original image
    file.save(original_path)
    
    # Transform image
    try:
        transformer.transform_image(original_path, transformed_path, style)
        
        # Save to history
        conn = get_db()
        c = conn.cursor()
        c.execute('''INSERT INTO history (user_id, original_image, transformed_image, style)
                     VALUES (?, ?, ?, ?)''',
                  (session['user_id'], original_filename, transformed_filename, style))
        conn.commit()
        conn.close()
        
        return jsonify({
            'success': True,
            'original': url_for('static', filename=f'uploads/original/{original_filename}'),
            'transformed': url_for('static', filename=f'uploads/transformed/{transformed_filename}'),
            'download': url_for('download', filename=transformed_filename)
        })
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/history')
def history():
    if 'user_id' not in session:
        return jsonify({'success': False, 'message': 'Unauthorized'}), 401
    
    conn = get_db()
    c = conn.cursor()
    c.execute('''SELECT * FROM history WHERE user_id = ? ORDER BY created_at DESC LIMIT 50''',
              (session['user_id'],))
    records = c.fetchall()
    conn.close()
    
    history_data = []
    for record in records:
        history_data.append({
            'id': record['id'],
            'original': url_for('static', filename=f'uploads/original/{record["original_image"]}'),
            'transformed': url_for('static', filename=f'uploads/transformed/{record["transformed_image"]}'),
            'style': record['style'],
            'date': record['created_at'],
            'download': url_for('download', filename=record['transformed_image'])
        })
    
    return jsonify({'success': True, 'history': history_data})

@app.route('/download/<filename>')
def download(filename):
    if 'user_id' not in session:
        return redirect(url_for('signin'))
    
    file_path = os.path.join('static/uploads/transformed', filename)
    if os.path.exists(file_path):
        return send_file(file_path, as_attachment=True)
    return "File not found", 404

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)