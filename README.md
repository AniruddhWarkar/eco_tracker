# EcoTrack

EcoTrack is a full-stack sustainable delivery platform for Mangalore that connects users with green-scored suppliers. It includes role-based dashboards, live GPS tracking, delivery payments, supplier sustainability analytics, and machine-learning based supplier classification.

## Features

- Separate dashboards for users, suppliers, and administrators
- Interactive pickup and drop-location selection
- Live supplier location tracking
- Three free deliveries, followed by per-delivery payments or subscriptions
- Monthly and yearly subscription plans
- Green supplier scoring using distance, vehicle type, energy source, and waste management
- KNN, Decision Tree, and Naive Bayes analytics
- SQLite-backed users, suppliers, deliveries, payments, and location logs

## Technology Stack

- Python 3
- Flask
- SQLite
- Pandas and NumPy
- Scikit-learn
- HTML, CSS, and JavaScript
- Leaflet.js and OpenStreetMap

## Getting Started

### Prerequisites

- Python 3.8 or newer
- pip

### Installation

```bash
cd ecotrack_v2
python -m pip install -r requirements.txt
python app.py
```

Open `http://localhost:5000` in your browser.

## Demo Accounts

| Role | Email | Password |
|---|---|---|
| Admin | admin@ecotrack.com | admin123 |
| User | riya@demo.com | user123 |
| User | arun@demo.com | user123 |
| Supplier | ramesh@supplier.com | sup123 |
| Supplier | priya@supplier.com | sup123 |
| Supplier | suresh@supplier.com | sup123 |

## Project Structure

```text
ecotrack_v2/
├── app.py
├── requirements.txt
├── README.md
├── HOW_TO_RUN.txt
├── data/
│   └── suppliers.csv
├── static/
└── templates/
    ├── landing.html
    ├── login.html
    ├── register.html
    ├── user_dashboard.html
    ├── supplier_dashboard.html
    └── admin_dashboard.html
```

## Usage

1. Register as a user or log in with a demo account.
2. Select pickup and drop locations on the map.
3. Submit a delivery request.
4. Log in as a supplier to accept and update the delivery.
5. Track the supplier from the user dashboard.
6. Log in as an administrator to view users, suppliers, deliveries, payments, and analytics.

## Database

The SQLite database is created automatically at `data/ecotrack.db` the first time the app starts. Demo accounts and supplier records are seeded automatically.

## License

This project is provided for educational and demonstration purposes.
