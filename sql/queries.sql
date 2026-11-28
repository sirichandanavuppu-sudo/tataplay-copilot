-- Q1. Total revenue, average recharge, and unique subscribers by plan
SELECT p.plan_name,
       SUM(r.amount_inr) AS revenue_inr,
       ROUND(AVG(r.amount_inr), 2) AS average_recharge_inr,
       COUNT(DISTINCT r.subscriber_id) AS subscribers
FROM recharges AS r
INNER JOIN subscribers AS s ON s.subscriber_id = r.subscriber_id
INNER JOIN plans AS p ON p.plan_id = s.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY revenue_inr DESC;

-- Q2. Subscribers with no successful recharge
SELECT s.subscriber_id, s.tenure_months
FROM subscribers AS s
LEFT JOIN recharges AS r
    ON r.subscriber_id = s.subscriber_id AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

-- Q3. Rank subscribers by successful recharge total within each city
WITH totals AS (
    SELECT s.city, s.subscriber_id, SUM(r.amount_inr) AS total_inr
    FROM subscribers AS s
    INNER JOIN recharges AS r ON r.subscriber_id = s.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.city, s.subscriber_id
)
SELECT city, subscriber_id, total_inr,
       RANK() OVER (PARTITION BY city ORDER BY total_inr DESC) AS spending_rank,
       DENSE_RANK() OVER (PARTITION BY city ORDER BY total_inr DESC) AS dense_rank,
       ROW_NUMBER() OVER (
           PARTITION BY city ORDER BY total_inr DESC, subscriber_id
       ) AS row_num
FROM totals
ORDER BY city, row_num;

-- Q4. Running total of successful recharges for TP00010
SELECT recharge_id, recharge_date, amount_inr,
       SUM(amount_inr) OVER (
           ORDER BY recharge_date, recharge_id
           ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
       ) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010' AND status = 'success'
ORDER BY recharge_date, recharge_id;