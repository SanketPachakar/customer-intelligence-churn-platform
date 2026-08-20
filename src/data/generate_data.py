"""
Generates synthetic-but-realistic multi-source customer data:
customers, transactions, support_tickets, reviews, web_events, subscriptions, payments.

Why synthetic: a real 1M-row, 7-table linked dataset (purchases + support + reviews +
web activity + payments) doesn't exist pre-packaged anywhere. Every public churn
dataset (Telco, Olist) only covers 1-2 of these sources. Generating it ourselves,
with realistic correlations (unhappy customers DO get worse reviews and more tickets),
is the standard approach for this kind of project.

Usage: python src/data/generate_data.py --n_customers 5000
"""
import argparse
import csv
import random
from datetime import datetime, timedelta

random.seed(42)

FIRST_NAMES = ["Aarav","Vivaan","Aditya","Vihaan","Arjun","Sai","Reyansh","Krishna","Ishaan","Rohan",
               "Ananya","Diya","Saanvi","Aadhya","Kiara","Myra","Anika","Navya","Riya","Priya",
               "James","Mary","John","Patricia","Michael","Jennifer","David","Linda","Robert","Elizabeth"]
LAST_NAMES = ["Sharma","Verma","Patel","Gupta","Kumar","Singh","Reddy","Rao","Nair","Iyer",
              "Smith","Johnson","Williams","Brown","Jones","Garcia","Miller","Davis","Wilson","Moore"]
CITIES = [("Mumbai","Maharashtra"),("Delhi","Delhi"),("Bengaluru","Karnataka"),("Pune","Maharashtra"),
          ("Chennai","Tamil Nadu"),("Hyderabad","Telangana"),("Kolkata","West Bengal"),
          ("Ahmedabad","Gujarat"),("Jaipur","Rajasthan"),("Lucknow","Uttar Pradesh")]
PRODUCTS = [
    ("P001","Wireless Earbuds Pro","Electronics",2999),
    ("P002","Smart Fitness Band","Electronics",1999),
    ("P003","Premium Yoga Mat","Fitness",1499),
    ("P004","Organic Green Tea (100g)","Grocery",399),
    ("P005","Bluetooth Speaker Mini","Electronics",2499),
    ("P006","Running Shoes","Fitness",3499),
    ("P007","Skincare Combo Kit","Beauty",1899),
    ("P008","Laptop Backpack","Accessories",1799),
    ("P009","Stainless Steel Bottle","Accessories",599),
    ("P010","Air Fryer 4L","Home",4999),
    ("P011","Protein Powder 1kg","Fitness",2199),
    ("P012","Wireless Mouse","Electronics",899),
]
NEG_PHRASES = [
    "Support never responds on time.", "Delivery was terrible and delayed by a week.",
    "Product stopped working after two weeks.", "Very disappointed with the service.",
    "Refund process is painful and slow.", "Customer support was rude and unhelpful.",
    "Item arrived damaged, no follow-up from the team.", "Overpriced for the quality received.",
    "App keeps crashing, very frustrating experience.", "Cancelled my subscription, too many issues.",
]
NEU_PHRASES = [
    "Product is okay, does the job.", "Average experience, nothing special.",
    "Delivery was on time but packaging could improve.", "It's fine for the price.",
    "Works as expected, no complaints so far.",
]
POS_PHRASES = [
    "Absolutely love this product, works great!", "Fast delivery and excellent quality.",
    "Support team resolved my issue within minutes.", "Best purchase I've made this year.",
    "Great value for money, highly recommend.", "Packaging was neat and product exceeded expectations.",
]
TICKET_TYPES = ["Delivery Delay","Payment Issue","Product Defect","Subscription Cancellation",
                "Refund Request","Technical Issue","Billing Query","General Inquiry"]

def rand_date(start, end):
    delta = end - start
    return start + timedelta(days=random.randint(0, max(delta.days,0)),
                              seconds=random.randint(0, 86399))

def generate(n_customers=5000, out_dir="data/raw"):
    today = datetime(2026, 8, 13)
    signup_start = today - timedelta(days=730)

    customers, subscriptions, transactions, tickets, reviews, web_events = [], [], [], [], [], []
    txn_id, ticket_id, review_id, event_id = 1, 1, 1, 1

    for cid in range(1, n_customers + 1):
        fname, lname = random.choice(FIRST_NAMES), random.choice(LAST_NAMES)
        city, state = random.choice(CITIES)
        signup_date = rand_date(signup_start, today - timedelta(days=5))
        age = random.randint(18, 65)

        # Latent "unhappiness" score drives correlated behavior across all tables
        unhappiness = random.betavariate(2, 5)  # skewed toward happy customers

        plan = random.choices(["Basic","Standard","Premium"], weights=[0.5,0.35,0.15])[0]
        plan_price = {"Basic":299,"Standard":699,"Premium":1299}[plan]
        sub_status = "active"
        cancel_date = ""
        if random.random() < (0.10 + unhappiness * 0.45):
            sub_status = "cancelled"
            cancel_date = rand_date(signup_date, today).strftime("%Y-%m-%d")

        customers.append({
            "customer_id": cid, "first_name": fname, "last_name": lname,
            "email": f"{fname.lower()}.{lname.lower()}{cid}@example.com",
            "age": age, "city": city, "state": state,
            "signup_date": signup_date.strftime("%Y-%m-%d"),
        })
        subscriptions.append({
            "customer_id": cid, "plan": plan, "monthly_price": plan_price,
            "status": sub_status, "start_date": signup_date.strftime("%Y-%m-%d"),
            "cancel_date": cancel_date,
        })

        # Transactions: fewer/older purchases for unhappy customers (proxy for churn risk)
        n_txn = max(0, int(random.gauss(12 * (1 - unhappiness * 0.7), 5)))
        last_active_window = today - timedelta(days=int(unhappiness * 150))
        failed_payments = 0
        for _ in range(n_txn):
            txn_date = rand_date(signup_date, min(last_active_window, today))
            product = random.choice(PRODUCTS)
            qty = random.randint(1, 3)
            failed = random.random() < (0.03 + unhappiness * 0.15)
            if failed:
                failed_payments += 1
            transactions.append({
                "transaction_id": txn_id, "customer_id": cid, "product_id": product[0],
                "product_name": product[1], "category": product[2],
                "quantity": qty, "amount": round(product[3] * qty * random.uniform(0.9, 1.05), 2),
                "transaction_date": txn_date.strftime("%Y-%m-%d %H:%M:%S"),
                "payment_status": "failed" if failed else "success",
            })
            txn_id += 1

        # Support tickets: more frequent + slower resolution for unhappy customers
        n_tickets = max(0, int(random.gauss(1 + unhappiness * 6, 2)))
        for _ in range(n_tickets):
            t_date = rand_date(signup_date, today)
            resolution_hours = max(1, random.gauss(6 + unhappiness * 60, 15))
            resolved = random.random() > (unhappiness * 0.3)
            tickets.append({
                "ticket_id": ticket_id, "customer_id": cid,
                "ticket_type": random.choice(TICKET_TYPES),
                "created_date": t_date.strftime("%Y-%m-%d"),
                "resolved": resolved,
                "resolution_time_hours": round(resolution_hours, 1) if resolved else "",
                "satisfaction_rating": random.randint(1,2) if unhappiness > 0.6 else random.randint(3,5),
            })
            ticket_id += 1

        # Reviews: sentiment-bearing text correlated with unhappiness
        n_reviews = max(0, int(random.gauss(2, 1.5)))
        for _ in range(n_reviews):
            r_date = rand_date(signup_date, today)
            if random.random() < unhappiness:
                text, rating = random.choice(NEG_PHRASES), random.randint(1,2)
            elif random.random() < 0.3:
                text, rating = random.choice(NEU_PHRASES), 3
            else:
                text, rating = random.choice(POS_PHRASES), random.randint(4,5)
            reviews.append({
                "review_id": review_id, "customer_id": cid, "review_date": r_date.strftime("%Y-%m-%d"),
                "rating": rating, "review_text": text,
            })
            review_id += 1

        # Web events: engagement drops as unhappiness rises
        n_sessions = max(0, int(random.gauss(30 * (1 - unhappiness * 0.6), 10)))
        for _ in range(min(n_sessions, 60)):
            e_date = rand_date(signup_date, min(last_active_window, today))
            web_events.append({
                "event_id": event_id, "customer_id": cid,
                "event_date": e_date.strftime("%Y-%m-%d"),
                "session_duration_sec": max(10, int(random.gauss(240, 120))),
                "pages_viewed": max(1, int(random.gauss(5, 3))),
            })
            event_id += 1

    def write_csv(rows, name, fields):
        with open(f"{out_dir}/{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    write_csv(customers, "customers", list(customers[0].keys()))
    write_csv(subscriptions, "subscriptions", list(subscriptions[0].keys()))
    write_csv(transactions, "transactions", list(transactions[0].keys()))
    write_csv(tickets, "support_tickets", list(tickets[0].keys()))
    write_csv(reviews, "reviews", list(reviews[0].keys()))
    write_csv(web_events, "web_events", list(web_events[0].keys()))

    print(f"Generated: {len(customers)} customers, {len(transactions)} transactions, "
          f"{len(tickets)} tickets, {len(reviews)} reviews, {len(web_events)} web events, "
          f"{len(subscriptions)} subscriptions -> {out_dir}/")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n_customers", type=int, default=5000)
    p.add_argument("--out_dir", type=str, default="data/raw")
    args = p.parse_args()
    generate(args.n_customers, args.out_dir)
