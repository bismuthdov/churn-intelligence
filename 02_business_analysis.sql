USE customer_churn;

-- Customer Churn Prediction & Retention Analytics
-- Business Analysis


-- 1. Overall Customer Churn Rate

SELECT
    COUNT(*) AS TotalCustomers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS ChurnedCustomers,
    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        * 100.0 / COUNT(*), 2
    ) AS ChurnRate
FROM customers;

-- 2. Churn Rate by Contract Type

SELECT contractName,
    COUNT(*) AS TotalCustomers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS ChurnedCustomers,
    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        * 100.0 / COUNT(*), 2
    ) AS ChurnRate
FROM customers
INNER JOIN billing
ON customers.customerID = billing.customerID
INNER JOIN contracts
ON billing.contractID = contracts.contractID
GROUP BY contractName
ORDER BY ChurnRate DESC;

-- 3. Monthly Revenue Lost Due to Churn

SELECT
    ROUND(SUM(MonthlyCharges), 2) AS TotalMonthlyRevenue,

    ROUND(SUM(CASE
        WHEN Churn = 'Yes' THEN MonthlyCharges
        ELSE 0
    END), 2) AS LostMonthlyRevenue,

    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN MonthlyCharges ELSE 0 END)
        * 100.0 / SUM(MonthlyCharges), 2
    ) AS RevenueLossPercentage

FROM customers
INNER JOIN billing
ON customers.customerID = billing.customerID;

-- 4. Churn Rate by Tenure Group

SELECT
    CASE
        WHEN tenure <= 12 THEN '0-12 months'
        WHEN tenure <= 24 THEN '13-24 months'
        WHEN tenure <= 48 THEN '25-48 months'
        ELSE '49+ months'
    END AS TenureGroup,

    COUNT(*) AS TotalCustomers,

    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        AS ChurnedCustomers,

    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        * 100.0 / COUNT(*), 2
    ) AS ChurnRate

FROM customers
GROUP BY TenureGroup
ORDER BY ChurnRate DESC;

-- 5. Identifying High-Risk Customer Segments

WITH CustomerSegments AS (
    SELECT
        contractName,
        InternetService,
        PaymentMethod,
        COUNT(*) AS TotalCustomers,

        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
            AS ChurnedCustomers,

        ROUND(
            SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
            * 100.0 / COUNT(*), 2
        ) AS ChurnRate

    FROM customers
    INNER JOIN billing
    ON customers.customerID = billing.customerID
    INNER JOIN contracts
    ON billing.contractID = contracts.contractID
    INNER JOIN services
    ON customers.customerID = services.customerID

    GROUP BY contractName, InternetService, PaymentMethod
)

SELECT *
FROM CustomerSegments
WHERE TotalCustomers >= 50
ORDER BY ChurnRate DESC
LIMIT 10;
