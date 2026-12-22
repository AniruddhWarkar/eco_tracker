"""
EcoTrack v2 - Full Stack App
Roles: Admin | User | Supplier
Features: Auth, GPS Tracking, Payments, ML Scoring
Run: python app.py  →  http://localhost:5000
"""

from flask import Flask, render_template, request, jsonify, session, redirect, url_for, g
from werkzeug.security import generate_password_hash, check_password_hash
import sqlite3, os, json
from datetime import datetime, timedelta
from functools import wraps
import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

app = Flask(__name__)
app.secret_key = 'ecotrack-secret-2024-mangalore'
DB = os.path.join(os.path.dirname(__file__), 'data', 'ecotrack.db')

# ═══════════════════════════════════════════════
#  DATABASE SETUP
# ═══════════════════════════════════════════════
def get_db():
    db = sqlite3.connect(DB)
    db.row_factory = sqlite3.Row
    return db

def init_db():
    os.makedirs(os.path.dirname(DB), exist_ok=True)
    db = get_db()
    db.executescript("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        phone TEXT,
        password TEXT NOT NULL,
        role TEXT DEFAULT 'user',  -- user / supplier / admin
        subscription TEXT DEFAULT 'free',  -- free / monthly / yearly
        sub_expiry TEXT,
        free_deliveries_used INTEGER DEFAULT 0,
        created_at TEXT DEFAULT (datetime('now')),
        is_active INTEGER DEFAULT 1
    );

    CREATE TABLE IF NOT EXISTS suppliers (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER REFERENCES users(id),
        vehicle_type TEXT DEFAULT 'electric',
        license_plate TEXT,
        current_lat REAL DEFAULT 12.8698,
        current_lng REAL DEFAULT 74.8431,
        is_available INTEGER DEFAULT 1,
        total_deliveries INTEGER DEFAULT 0,
        green_score REAL DEFAULT 0
    );

    CREATE TABLE IF NOT EXISTS deliveries (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER REFERENCES users(id),
        supplier_id INTEGER REFERENCES suppliers(id),
        pickup_address TEXT,
        pickup_lat REAL,
        pickup_lng REAL,
        drop_address TEXT,
        drop_lat REAL,
        drop_lng REAL,
        status TEXT DEFAULT 'pending',  -- pending/accepted/picked/delivered/cancelled
        payment_status TEXT DEFAULT 'pending',  -- pending/paid/free
        amount REAL DEFAULT 0,
        created_at TEXT DEFAULT (datetime('now')),
        picked_at TEXT,
        delivered_at TEXT,
        item_category TEXT DEFAULT 'general',
        notes TEXT
    );

    CREATE TABLE IF NOT EXISTS payments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER REFERENCES users(id),
        delivery_id INTEGER REFERENCES deliveries(id),
        payment_type TEXT,  -- per_delivery / monthly_sub / yearly_sub
        amount REAL,
        status TEXT DEFAULT 'success',
        created_at TEXT DEFAULT (datetime('now')),
        transaction_id TEXT
    );

    CREATE TABLE IF NOT EXISTS location_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        supplier_id INTEGER REFERENCES suppliers(id),
        delivery_id INTEGER REFERENCES deliveries(id),
        lat REAL,
        lng REAL,
        timestamp TEXT DEFAULT (datetime('now'))
    );
    """)

    # Seed admin
    admin_pw = generate_password_hash('admin123')
    db.execute("""INSERT OR IGNORE INTO users (name,email,phone,password,role,subscription)
                  VALUES ('Admin','admin@ecotrack.com','9000000000',?,'admin','yearly')""", (admin_pw,))

    # Seed demo users
    user_pw = generate_password_hash('user123')
    db.execute("""INSERT OR IGNORE INTO users (name,email,phone,password,role)
                  VALUES ('Riya Sharma','riya@demo.com','9876543210',?,'user')""", (user_pw,))
    db.execute("""INSERT OR IGNORE INTO users (name,email,phone,password,role)
                  VALUES ('Arun Kumar','arun@demo.com','9123456789',?,'user')""", (user_pw,))

    # Seed demo suppliers
    sup_pw = generate_password_hash('sup123')
    db.execute("""INSERT OR IGNORE INTO users (name,email,phone,password,role)
                  VALUES ('Ramesh Delivery','ramesh@supplier.com','9988776655',?,'supplier')""", (sup_pw,))
    db.execute("""INSERT OR IGNORE INTO users (name,email,phone,password,role)
                  VALUES ('Priya Logistics','priya@supplier.com','9977665544',?,'supplier')""", (sup_pw,))
    db.execute("""INSERT OR IGNORE INTO users (name,email,phone,password,role)
                  VALUES ('Suresh Transport','suresh@supplier.com','9966554433',?,'supplier')""", (sup_pw,))

    db.commit()

    # Create supplier profiles
    for email, veh, lat, lng, plate in [
        ('ramesh@supplier.com','electric',12.8698,74.8431,'KA19EV001'),
        ('priya@supplier.com','electric',12.8750,74.8500,'KA19EV002'),
        ('suresh@supplier.com','petrol',12.8600,74.8350,'KA19PT003'),
    ]:
        row = db.execute("SELECT id FROM users WHERE email=?", (email,)).fetchone()
        if row:
            uid = row['id']
            exists = db.execute("SELECT id FROM suppliers WHERE user_id=?", (uid,)).fetchone()
            if not exists:
                score = 90 if veh == 'electric' else 65
                db.execute("""INSERT INTO suppliers (user_id,vehicle_type,license_plate,current_lat,current_lng,green_score)
                              VALUES (?,?,?,?,?,?)""", (uid,veh,plate,lat,lng,score))
    db.commit()
    db.close()
    print("✅ Database ready")

# ═══════════════════════════════════════════════
#  AUTH HELPERS
# ═══════════════════════════════════════════════
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login_page'))
        return f(*args, **kwargs)
    return decorated

def role_required(*roles):
    def decorator(f):
        @wraps(f)
        def decorated(*args, **kwargs):
            if 'user_id' not in session:
                return redirect(url_for('login_page'))
            if session.get('role') not in roles:
                return jsonify({'error': 'Access denied'}), 403
            return f(*args, **kwargs)
        return decorated
    return decorator

def current_user():
    if 'user_id' in session:
        db = get_db()
        u = db.execute("SELECT * FROM users WHERE id=?", (session['user_id'],)).fetchone()
        db.close()
        return dict(u) if u else None
    return None

# ═══════════════════════════════════════════════
#  PAYMENT LOGIC
# ═══════════════════════════════════════════════
def check_payment_needed(user_id):
    db = get_db()
    user = db.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
    db.close()
    user = dict(user)

    if user['role'] in ('admin','supplier'):
        return {'can_deliver': True, 'amount': 0, 'reason': 'free'}

    # Check subscription
    if user['subscription'] in ('monthly','yearly') and user['sub_expiry']:
        expiry = datetime.fromisoformat(user['sub_expiry'])
        if datetime.now() < expiry:
            return {'can_deliver': True, 'amount': 0, 'reason': 'subscription'}

    # Free deliveries
    used = user['free_deliveries_used']
    if used < 3:
        return {'can_deliver': True, 'amount': 0, 'reason': f'free ({3-used} left)'}

    return {'can_deliver': True, 'amount': 200, 'reason': 'pay_per_delivery'}

# ═══════════════════════════════════════════════
#  ML SCORING
# ═══════════════════════════════════════════════
def get_supplier_green_score(distance_km, vehicle_type, waste_score=7, energy_type='solar'):
    dist_score    = max(0, 40 - distance_km * 0.1)
    vehicle_map   = {'electric': 30, 'petrol': 15, 'diesel': 5}
    vehicle_score = vehicle_map.get(vehicle_type.lower(), 10)
    waste_s       = (waste_score / 10) * 20
    energy_s      = 10 if energy_type == 'solar' else 0
    return round(min(100, max(0, dist_score + vehicle_score + waste_s + energy_s)), 1)

# ═══════════════════════════════════════════════
#  PAGES
# ═══════════════════════════════════════════════
@app.route('/')
def home():
    if 'user_id' in session:
        role = session.get('role')
        if role == 'admin':    return redirect(url_for('admin_dashboard'))
        if role == 'supplier': return redirect(url_for('supplier_dashboard'))
        return redirect(url_for('user_dashboard'))
    return render_template('landing.html')

@app.route('/login')
def login_page():
    if 'user_id' in session:
        return redirect(url_for('home'))
    return render_template('login.html')

@app.route('/register')
def register_page():
    return render_template('register.html')

@app.route('/dashboard/user')
@login_required
def user_dashboard():
    if session.get('role') not in ('user','admin'):
        return redirect(url_for('home'))
    return render_template('user_dashboard.html')

@app.route('/dashboard/supplier')
@login_required
def supplier_dashboard():
    if session.get('role') not in ('supplier','admin'):
        return redirect(url_for('home'))
    return render_template('supplier_dashboard.html')

@app.route('/dashboard/admin')
@login_required
def admin_dashboard():
    if session.get('role') != 'admin':
        return redirect(url_for('home'))
    return render_template('admin_dashboard.html')

# ═══════════════════════════════════════════════
#  AUTH API
# ═══════════════════════════════════════════════
@app.route('/api/auth/register', methods=['POST'])
def api_register():
    d = request.json
    db = get_db()
    try:
        existing = db.execute("SELECT id FROM users WHERE email=?", (d['email'],)).fetchone()
        if existing:
            return jsonify({'error': 'Email already registered'}), 400
        pw = generate_password_hash(d['password'])
        role = d.get('role', 'user')
        if role not in ('user', 'supplier'):
            role = 'user'
        db.execute("""INSERT INTO users (name,email,phone,password,role) VALUES (?,?,?,?,?)""",
                   (d['name'], d['email'], d.get('phone',''), pw, role))
        db.commit()
        uid = db.execute("SELECT id FROM users WHERE email=?", (d['email'],)).fetchone()['id']
        if role == 'supplier':
            db.execute("""INSERT INTO suppliers (user_id,vehicle_type,license_plate,current_lat,current_lng,green_score)
                          VALUES (?,?,?,?,?,?)""",
                       (uid, d.get('vehicle_type','electric'), d.get('license_plate','KA00XX000'),
                        12.8698, 74.8431, 80.0))
            db.commit()
        db.close()
        return jsonify({'success': True, 'message': 'Registered! Please login.'})
    except Exception as e:
        db.close()
        return jsonify({'error': str(e)}), 500

@app.route('/api/auth/login', methods=['POST'])
def api_login():
    d = request.json
    db = get_db()
    user = db.execute("SELECT * FROM users WHERE email=?", (d['email'],)).fetchone()
    db.close()
    if not user or not check_password_hash(user['password'], d['password']):
        return jsonify({'error': 'Invalid email or password'}), 401
    if not user['is_active']:
        return jsonify({'error': 'Account disabled. Contact admin.'}), 403
    session['user_id']   = user['id']
    session['user_name'] = user['name']
    session['role']      = user['role']
    session['email']     = user['email']
    return jsonify({'success': True, 'role': user['role'], 'name': user['name']})

@app.route('/api/auth/logout')
def api_logout():
    session.clear()
    return redirect(url_for('login_page'))

@app.route('/api/auth/me')
def api_me():
    if 'user_id' not in session:
        return jsonify({'logged_in': False})
    db = get_db()
    user = db.execute("SELECT id,name,email,phone,role,subscription,sub_expiry,free_deliveries_used FROM users WHERE id=?",
                      (session['user_id'],)).fetchone()
    db.close()
    pay = check_payment_needed(session['user_id'])
    u = dict(user)
    u['payment_info'] = pay
    u['logged_in'] = True
    return jsonify(u)

# ═══════════════════════════════════════════════
#  DELIVERY API
# ═══════════════════════════════════════════════
@app.route('/api/delivery/create', methods=['POST'])
@login_required
def create_delivery():
    if session.get('role') != 'user':
        return jsonify({'error': 'Only users can create deliveries'}), 403
    d = request.json
    uid = session['user_id']
    pay_info = check_payment_needed(uid)

    db = get_db()
    # Find nearest available supplier
    suppliers = db.execute("""SELECT s.*, u.name as sname FROM suppliers s
                               JOIN users u ON s.user_id=u.id
                               WHERE s.is_available=1""").fetchall()
    if not suppliers:
        db.close()
        return jsonify({'error': 'No suppliers available right now'}), 400

    # Pick nearest supplier using simple distance calc
    pickup_lat = float(d.get('pickup_lat', 12.8698))
    pickup_lng = float(d.get('pickup_lng', 74.8431))
    best = None
    best_dist = 9999
    for s in suppliers:
        dist = ((s['current_lat']-pickup_lat)**2 + (s['current_lng']-pickup_lng)**2)**0.5
        if dist < best_dist:
            best_dist = dist
            best = s

    amount = pay_info['amount']
    payment_status = 'free' if amount == 0 else 'pending'

    db.execute("""INSERT INTO deliveries
        (user_id,supplier_id,pickup_address,pickup_lat,pickup_lng,drop_address,drop_lat,drop_lng,
         status,payment_status,amount,item_category,notes)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (uid, best['id'], d['pickup_address'], pickup_lat, pickup_lng,
         d['drop_address'], float(d.get('drop_lat',12.88)), float(d.get('drop_lng',74.86)),
         'pending', payment_status, amount,
         d.get('item_category','general'), d.get('notes','')))

    delivery_id = db.execute("SELECT last_insert_rowid()").fetchone()[0]

    # If free, increment free delivery count
    user = db.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
    if amount == 0 and pay_info['reason'].startswith('free'):
        db.execute("UPDATE users SET free_deliveries_used=free_deliveries_used+1 WHERE id=?", (uid,))

    db.commit()
    db.close()
    return jsonify({
        'success': True,
        'delivery_id': delivery_id,
        'supplier_name': best['sname'],
        'amount': amount,
        'payment_needed': amount > 0
    })

@app.route('/api/delivery/my')
@login_required
def my_deliveries():
    uid = session['user_id']
    role = session.get('role')
    db = get_db()
    if role == 'admin':
        rows = db.execute("""SELECT d.*, u.name as user_name, u.phone as user_phone,
                              su.name as supplier_name
                              FROM deliveries d
                              JOIN users u ON d.user_id=u.id
                              JOIN suppliers s ON d.supplier_id=s.id
                              JOIN users su ON s.user_id=su.id
                              ORDER BY d.created_at DESC LIMIT 50""").fetchall()
    elif role == 'supplier':
        sup = db.execute("SELECT id FROM suppliers WHERE user_id=?", (uid,)).fetchone()
        if not sup:
            db.close()
            return jsonify([])
        rows = db.execute("""SELECT d.*, u.name as user_name, u.phone as user_phone
                              FROM deliveries d
                              JOIN users u ON d.user_id=u.id
                              WHERE d.supplier_id=?
                              ORDER BY d.created_at DESC LIMIT 30""", (sup['id'],)).fetchall()
    else:
        rows = db.execute("""SELECT d.*, su.name as supplier_name
                              FROM deliveries d
                              JOIN suppliers s ON d.supplier_id=s.id
                              JOIN users su ON s.user_id=su.id
                              WHERE d.user_id=?
                              ORDER BY d.created_at DESC""", (uid,)).fetchall()
    db.close()
    return jsonify([dict(r) for r in rows])

@app.route('/api/delivery/<int:did>/status', methods=['POST'])
@login_required
def update_delivery_status(did):
    d = request.json
    new_status = d.get('status')
    uid = session['user_id']
    role = session.get('role')
    db = get_db()
    delivery = db.execute("SELECT * FROM deliveries WHERE id=?", (did,)).fetchone()
    if not delivery:
        db.close()
        return jsonify({'error': 'Delivery not found'}), 404

    now = datetime.now().isoformat()
    if new_status == 'picked':
        db.execute("UPDATE deliveries SET status='picked', picked_at=? WHERE id=?", (now, did))
    elif new_status == 'delivered':
        db.execute("UPDATE deliveries SET status='delivered', delivered_at=? WHERE id=?", (now, did))
        sup = db.execute("SELECT id FROM suppliers WHERE user_id=?", (uid,)).fetchone()
        if sup:
            db.execute("UPDATE suppliers SET total_deliveries=total_deliveries+1 WHERE id=?", (sup['id'],))
    elif new_status in ('accepted', 'cancelled'):
        db.execute("UPDATE deliveries SET status=? WHERE id=?", (new_status, did))
    db.commit()
    db.close()
    return jsonify({'success': True, 'status': new_status})

# ═══════════════════════════════════════════════
#  GPS / LOCATION API
# ═══════════════════════════════════════════════
@app.route('/api/location/update', methods=['POST'])
@login_required
def update_location():
    d = request.json
    uid = session['user_id']
    db = get_db()
    sup = db.execute("SELECT id FROM suppliers WHERE user_id=?", (uid,)).fetchone()
    if not sup:
        db.close()
        return jsonify({'error': 'Not a supplier'}), 403
    sid = sup['id']
    lat = float(d['lat'])
    lng = float(d['lng'])
    db.execute("UPDATE suppliers SET current_lat=?, current_lng=? WHERE id=?", (lat, lng, sid))
    # Log location
    if d.get('delivery_id'):
        db.execute("INSERT INTO location_log (supplier_id,delivery_id,lat,lng) VALUES (?,?,?,?)",
                   (sid, d['delivery_id'], lat, lng))
    db.commit()
    db.close()
    return jsonify({'success': True})

@app.route('/api/location/suppliers')
@login_required
def get_supplier_locations():
    db = get_db()
    rows = db.execute("""SELECT s.id, s.current_lat, s.current_lng, s.vehicle_type,
                          s.is_available, s.green_score, u.name
                          FROM suppliers s JOIN users u ON s.user_id=u.id""").fetchall()
    db.close()
    return jsonify([dict(r) for r in rows])

@app.route('/api/location/delivery/<int:did>')
@login_required
def track_delivery(did):
    db = get_db()
    delivery = db.execute("SELECT * FROM deliveries WHERE id=?", (did,)).fetchone()
    if not delivery:
        db.close()
        return jsonify({'error': 'Not found'}), 404
    sup = db.execute("""SELECT s.current_lat, s.current_lng, s.vehicle_type, u.name, s.green_score
                         FROM suppliers s JOIN users u ON s.user_id=u.id
                         WHERE s.id=?""", (delivery['supplier_id'],)).fetchone()
    recent = db.execute("""SELECT lat,lng,timestamp FROM location_log
                            WHERE delivery_id=? ORDER BY id DESC LIMIT 20""", (did,)).fetchall()
    db.close()
    return jsonify({
        'delivery': dict(delivery),
        'supplier': dict(sup) if sup else {},
        'trail': [dict(r) for r in recent]
    })

# ═══════════════════════════════════════════════
#  PAYMENT API
# ═══════════════════════════════════════════════
@app.route('/api/payment/info')
@login_required
def payment_info():
    return jsonify(check_payment_needed(session['user_id']))

@app.route('/api/payment/subscribe', methods=['POST'])
@login_required
def subscribe():
    d = request.json
    plan = d.get('plan')  # monthly / yearly
    uid = session['user_id']
    plans = {'monthly': (1666, 30), 'yearly': (19000, 365)}
    if plan not in plans:
        return jsonify({'error': 'Invalid plan'}), 400
    amount, days = plans[plan]
    expiry = (datetime.now() + timedelta(days=days)).isoformat()
    import random, string
    txn_id = 'TXN' + ''.join(random.choices(string.ascii_uppercase+string.digits, k=10))
    db = get_db()
    db.execute("UPDATE users SET subscription=?, sub_expiry=? WHERE id=?", (plan, expiry, uid))
    db.execute("""INSERT INTO payments (user_id,payment_type,amount,status,transaction_id)
                  VALUES (?,?,?,'success',?)""", (uid, f'{plan}_sub', amount, txn_id))
    db.commit()
    db.close()
    return jsonify({'success': True, 'plan': plan, 'amount': amount,
                    'expiry': expiry, 'transaction_id': txn_id})

@app.route('/api/payment/pay_delivery', methods=['POST'])
@login_required
def pay_delivery():
    d = request.json
    did = d.get('delivery_id')
    uid = session['user_id']
    import random, string
    txn_id = 'TXN' + ''.join(random.choices(string.ascii_uppercase+string.digits, k=10))
    db = get_db()
    db.execute("UPDATE deliveries SET payment_status='paid' WHERE id=? AND user_id=?", (did, uid))
    db.execute("""INSERT INTO payments (user_id,delivery_id,payment_type,amount,status,transaction_id)
                  VALUES (?,?,?,200,'success',?)""", (uid, did, 'per_delivery', txn_id))
    db.commit()
    db.close()
    return jsonify({'success': True, 'transaction_id': txn_id, 'amount': 200})

# ═══════════════════════════════════════════════
#  ADMIN API
# ═══════════════════════════════════════════════
@app.route('/api/admin/stats')
@role_required('admin')
def admin_stats():
    db = get_db()
    stats = {
        'total_users':     db.execute("SELECT COUNT(*) FROM users WHERE role='user'").fetchone()[0],
        'total_suppliers': db.execute("SELECT COUNT(*) FROM users WHERE role='supplier'").fetchone()[0],
        'total_deliveries':db.execute("SELECT COUNT(*) FROM deliveries").fetchone()[0],
        'completed':       db.execute("SELECT COUNT(*) FROM deliveries WHERE status='delivered'").fetchone()[0],
        'pending':         db.execute("SELECT COUNT(*) FROM deliveries WHERE status='pending'").fetchone()[0],
        'total_revenue':   db.execute("SELECT COALESCE(SUM(amount),0) FROM payments WHERE status='success'").fetchone()[0],
        'premium_users':   db.execute("SELECT COUNT(*) FROM users WHERE subscription!='free'").fetchone()[0],
    }
    db.close()
    return jsonify(stats)

@app.route('/api/admin/users')
@role_required('admin')
def admin_users():
    db = get_db()
    rows = db.execute("""SELECT id,name,email,phone,role,subscription,sub_expiry,
                          free_deliveries_used,created_at,is_active FROM users ORDER BY id""").fetchall()
    db.close()
    return jsonify([dict(r) for r in rows])

@app.route('/api/admin/user/<int:uid>/toggle', methods=['POST'])
@role_required('admin')
def toggle_user(uid):
    db = get_db()
    user = db.execute("SELECT is_active FROM users WHERE id=?", (uid,)).fetchone()
    new_state = 0 if user['is_active'] else 1
    db.execute("UPDATE users SET is_active=? WHERE id=?", (new_state, uid))
    db.commit()
    db.close()
    return jsonify({'success': True, 'is_active': new_state})

@app.route('/api/admin/payments')
@role_required('admin')
def admin_payments():
    db = get_db()
    rows = db.execute("""SELECT p.*, u.name, u.email FROM payments p
                          JOIN users u ON p.user_id=u.id ORDER BY p.id DESC LIMIT 50""").fetchall()
    db.close()
    return jsonify([dict(r) for r in rows])

# ═══════════════════════════════════════════════
#  SUPPLIER DASHBOARD API
# ═══════════════════════════════════════════════
@app.route('/api/supplier/pending')
@login_required
def supplier_pending():
    uid = session['user_id']
    db = get_db()
    sup = db.execute("SELECT id FROM suppliers WHERE user_id=?", (uid,)).fetchone()
    if not sup:
        db.close()
        return jsonify([])
    rows = db.execute("""SELECT d.*, u.name as user_name, u.phone as user_phone
                          FROM deliveries d JOIN users u ON d.user_id=u.id
                          WHERE d.supplier_id=? AND d.status IN ('pending','accepted','picked')
                          ORDER BY d.created_at DESC""", (sup['id'],)).fetchall()
    db.close()
    return jsonify([dict(r) for r in rows])

@app.route('/api/supplier/toggle_availability', methods=['POST'])
@login_required
def toggle_availability():
    uid = session['user_id']
    db = get_db()
    sup = db.execute("SELECT id,is_available FROM suppliers WHERE user_id=?", (uid,)).fetchone()
    if not sup:
        db.close()
        return jsonify({'error': 'Not a supplier'}), 403
    new = 0 if sup['is_available'] else 1
    db.execute("UPDATE suppliers SET is_available=? WHERE id=?", (new, sup['id']))
    db.commit()
    db.close()
    return jsonify({'success': True, 'is_available': new})

# ═══════════════════════════════════════════════
#  ML / ANALYTICS API (original EcoTrack)
# ═══════════════════════════════════════════════
@app.route('/api/ml/suppliers')
@role_required('admin')
def ml_suppliers():
    csv_path = os.path.join(os.path.dirname(__file__), 'data', 'suppliers.csv')
    if not os.path.exists(csv_path):
        return jsonify({'error': 'suppliers.csv not found'}), 404
    df = pd.read_csv(csv_path)
    vehicle_order = {'diesel': 0, 'petrol': 1, 'electric': 2}
    df['vehicle_encoded'] = df['vehicle_type'].map(vehicle_order)
    df['energy_encoded']  = (df['energy_type'] == 'solar').astype(int)
    def score(row):
        d = max(0,40-row['distance_km']*0.1)
        v = {'electric':30,'petrol':15,'diesel':5}.get(row['vehicle_type'],10)
        w = (row['waste_score']/10)*20
        e = 10 if row['energy_type']=='solar' else 0
        return round(min(100,d+v+w+e),1)
    df['green_score'] = df.apply(score, axis=1)
    df['grade'] = df['green_score'].apply(lambda s: 'Green' if s>=75 else ('Moderate' if s>=50 else 'Red Flag'))
    df['is_green'] = (df['green_score']>=75).astype(int)
    features = ['distance_km','vehicle_encoded','waste_score','energy_encoded','rating']
    X,y = df[features],df['is_green']
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
    sc = StandardScaler(); Xtr=sc.fit_transform(X_train); Xte=sc.transform(X_test)
    knn=KNeighborsClassifier(n_neighbors=3).fit(Xtr,y_train)
    dt=DecisionTreeClassifier(max_depth=4,random_state=42).fit(X_train,y_train)
    nb=GaussianNB().fit(X_train,y_train)
    accs = {
        'KNN': round(accuracy_score(y_test,knn.predict(Xte))*100,1),
        'Decision Tree': round(accuracy_score(y_test,dt.predict(X_test))*100,1),
        'Naive Bayes': round(accuracy_score(y_test,nb.predict(X_test))*100,1),
    }
    feat_imp = dict(zip(features, dt.feature_importances_.tolist()))
    return jsonify({
        'suppliers': df.to_dict(orient='records'),
        'accuracies': accs,
        'feature_importance': feat_imp,
        'summary': {
            'total':int(len(df)),'green':int((df['grade']=='Green').sum()),
            'moderate':int((df['grade']=='Moderate').sum()),
            'red_flag':int((df['grade']=='Red Flag').sum()),
            'avg_score':round(float(df['green_score'].mean()),1)
        }
    })

if __name__ == '__main__':
    print("\n🌿 EcoTrack v2 — Starting...")
    init_db()
    print("   Open browser → http://localhost:5000")
    print("\n   Demo Accounts:")
    print("   Admin    : admin@ecotrack.com    / admin123")
    print("   User     : riya@demo.com         / user123")
    print("   Supplier : ramesh@supplier.com   / sup123\n")
    app.run(debug=True, port=5000)
