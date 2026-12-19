import sqlite3

conn = sqlite3.connect("company.db")

conn.execute("""
CREATE TABLE IF NOT EXISTS customers (
    customer_id INTEGER PRIMARY KEY,
    name TEXT,
    department TEXT,
    location TEXT,
    order_value REAL,
    complaint TEXT
)
""")

data = [
    (101, "Ahmed", "Electronics", "Bangalore", 5000, "Package arrived late"),
    (102, "Ravi", "Furniture", "Mumbai", 8000, "Product damaged"),
    (103, "John", "Electronics", "Delhi", 3000, "Shipment not received"),
    (104, "Priya", "Clothing", "Bangalore", 6000, "Payment failed"),
    (105, "Neha", "Furniture", "Bangalore", 12000, "Delivery delayed by five days"),
    (106, "Rahul", "Electronics", "Chennai", 9000, "Received wrong product"),
    (107, "Sara", "Clothing", "Mumbai", 4500, "Courier never arrived"),
    (108, "Amit", "Furniture", "Delhi", 15000, "Excellent service"),
    (109, "Zoya", "Electronics", "Bangalore", 7500, "Device stopped working"),
    (110, "Kiran", "Clothing", "Hyderabad", 3500, "Parcel arrived after expected date")
]

conn.executemany("""
INSERT OR IGNORE INTO customers
VALUES (?, ?, ?, ?, ?, ?)
""", data)

conn.commit()

for row in conn.execute("SELECT * FROM customers"):
    print(row)

conn.close()

print("Database created successfully!")