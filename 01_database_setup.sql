CREATE DATABASE customer_churn;
USE customer_churn;

CREATE TABLE contracts (
    contractID INT PRIMARY KEY,
    contractName VARCHAR(30) NOT NULL UNIQUE
);

INSERT INTO contracts (contractID, contractName)
VALUES
    (1, 'Month-to-month'),
    (2, 'One year'),
    (3, 'Two year');

CREATE TABLE customers (
	customerID VARCHAR(20) PRIMARY KEY,
    gender ENUM('Male', 'Female') NOT NULL,
    SeniorCitizen BOOLEAN NOT NULL CHECK (SeniorCitizen IN (0, 1)),
    Partner ENUM('Yes', 'No') NOT NULL,
    Dependents ENUM('Yes', 'No') NOT NULL,
    tenure INT NOT NULL CHECK ( tenure >=0),
    Churn ENUM('Yes', 'No') NOT NULL
);
    
CREATE TABLE billing (
	customerID VARCHAR(20) PRIMARY KEY,
    contractID INT NOT NULL,
	MonthlyCharges DECIMAL(10,2) NOT NULL CHECK ( MonthlyCharges >=0),
	TotalCharges DECIMAL(10,2) CHECK ( TotalCharges >=0),
	PaymentMethod VARCHAR(50) NOT NULL,
    PaperlessBilling ENUM('Yes', 'No') NOT NULL,
	FOREIGN KEY (customerID)
	REFERENCES customers(customerID),
	FOREIGN KEY (contractID)
    REFERENCES contracts(contractID)
);

CREATE TABLE services (
	customerID VARCHAR(20) PRIMARY KEY,
	PhoneService ENUM('Yes', 'No') NOT NULL,
    MultipleLines ENUM('Yes', 'No', 'No phone service') NOT NULL,
    InternetService ENUM('DSL', 'Fiber optic', 'No') NOT NULL,
    OnlineSecurity ENUM('Yes', 'No', 'No internet service') NOT NULL,
    OnlineBackup ENUM('Yes', 'No', 'No internet service') NOT NULL,
    DeviceProtection ENUM('Yes', 'No', 'No internet service') NOT NULL,
    TechSupport ENUM('Yes', 'No', 'No internet service') NOT NULL,
    StreamingTV ENUM('Yes', 'No', 'No internet service') NOT NULL,
    StreamingMovies ENUM('Yes', 'No', 'No internet service') NOT NULL,
    FOREIGN KEY (customerID)
	REFERENCES customers(customerID)
);

INSERT INTO customers (
    customerID, gender, SeniorCitizen,
    Partner, Dependents, tenure, Churn
)
SELECT customerID, gender, SeniorCitizen,
       Partner, Dependents, tenure, Churn
FROM raw_customers;

INSERT INTO services (
    customerID, PhoneService, MultipleLines, InternetService, OnlineSecurity,
    OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies
)
SELECT customerID, PhoneService, MultipleLines, InternetService, OnlineSecurity,
    OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies
FROM raw_customers;

INSERT INTO billing (
	customerID , contractID, MonthlyCharges,
    TotalCharges, PaymentMethod, PaperlessBilling)
SELECT customerID, contractID, MonthlyCharges,
       CAST(NULLIF(TRIM(TotalCharges), '') AS DECIMAL(10,2)) AS TotalCharges,
       PaymentMethod, PaperlessBilling
FROM raw_customers
INNER JOIN contracts
ON raw_customers.Contract = contracts.contractName;
