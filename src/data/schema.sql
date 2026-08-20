-- Customer Intelligence Platform: PostgreSQL Schema
-- Run: psql -U admin -d customer_intel -f src/data/schema.sql

CREATE TABLE IF NOT EXISTS customers (
    customer_id     INTEGER PRIMARY KEY,
    first_name      VARCHAR(100),
    last_name       VARCHAR(100),
    email           VARCHAR(255),
    age             INTEGER,
    city            VARCHAR(100),
    state           VARCHAR(100),
    signup_date     DATE
);

CREATE TABLE IF NOT EXISTS subscriptions (
    subscription_id SERIAL PRIMARY KEY,
    customer_id     INTEGER REFERENCES customers(customer_id),
    plan            VARCHAR(50),
    monthly_price   NUMERIC(10,2),
    status          VARCHAR(20),
    start_date      DATE,
    cancel_date     DATE
);

CREATE TABLE IF NOT EXISTS products (
    product_id      VARCHAR(10) PRIMARY KEY,
    product_name    VARCHAR(255),
    category        VARCHAR(100),
    price           NUMERIC(10,2)
);

CREATE TABLE IF NOT EXISTS transactions (
    transaction_id   SERIAL PRIMARY KEY,
    customer_id      INTEGER REFERENCES customers(customer_id),
    product_id       VARCHAR(10) REFERENCES products(product_id),
    quantity         INTEGER,
    amount           NUMERIC(10,2),
    transaction_date TIMESTAMP,
    payment_status   VARCHAR(20)
);

CREATE TABLE IF NOT EXISTS support_tickets (
    ticket_id             SERIAL PRIMARY KEY,
    customer_id           INTEGER REFERENCES customers(customer_id),
    ticket_type           VARCHAR(50),
    created_date          DATE,
    resolved               BOOLEAN,
    resolution_time_hours NUMERIC(10,2),
    satisfaction_rating   INTEGER
);

CREATE TABLE IF NOT EXISTS reviews (
    review_id     SERIAL PRIMARY KEY,
    customer_id   INTEGER REFERENCES customers(customer_id),
    review_date   DATE,
    rating        INTEGER,
    review_text   TEXT
);

CREATE TABLE IF NOT EXISTS web_events (
    event_id             SERIAL PRIMARY KEY,
    customer_id          INTEGER REFERENCES customers(customer_id),
    event_date           DATE,
    session_duration_sec INTEGER,
    pages_viewed         INTEGER
);

CREATE TABLE IF NOT EXISTS churn_predictions (
    customer_id       INTEGER REFERENCES customers(customer_id),
    churn_probability NUMERIC(5,4),
    scored_at         TIMESTAMP DEFAULT NOW(),
    PRIMARY KEY (customer_id, scored_at)
);

CREATE TABLE IF NOT EXISTS customer_segments (
    customer_id INTEGER REFERENCES customers(customer_id) PRIMARY KEY,
    segment     VARCHAR(50),
    clv         NUMERIC(12,2),
    revenue_at_risk NUMERIC(12,2)
);

-- Example analytical queries (JOIN + GROUP BY + window functions + CTE)

-- 1. Revenue at risk by city, ranked
WITH city_risk AS (
    SELECT c.city,
           SUM(cs.revenue_at_risk) AS total_risk,
           COUNT(*) AS customer_count
    FROM customers c
    JOIN customer_segments cs ON cs.customer_id = c.customer_id
    GROUP BY c.city
)
SELECT city, total_risk, customer_count,
       RANK() OVER (ORDER BY total_risk DESC) AS risk_rank
FROM city_risk;

-- 2. Customers with rising ticket volume in last 30 days vs their historical average
SELECT customer_id,
       COUNT(*) FILTER (WHERE created_date >= CURRENT_DATE - INTERVAL '30 days') AS tickets_last_30d,
       COUNT(*) AS total_tickets,
       ROUND(COUNT(*) FILTER (WHERE created_date >= CURRENT_DATE - INTERVAL '30 days')::NUMERIC
             / NULLIF(COUNT(*), 0), 2) AS recent_ticket_share
FROM support_tickets
GROUP BY customer_id
HAVING COUNT(*) FILTER (WHERE created_date >= CURRENT_DATE - INTERVAL '30 days') > 0
ORDER BY recent_ticket_share DESC;
