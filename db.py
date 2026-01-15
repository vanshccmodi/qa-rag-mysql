import mysql.connector
import os

# -------------------------------------------------
# Database Connection (Transaction-safe)
# -------------------------------------------------
conn = mysql.connector.connect(
    host=os.getenv("MYSQL_HOST", "localhost"),
    port=int(os.getenv("MYSQL_PORT", 3306)),
    user=os.getenv("MYSQL_USER", "root"),
    password=os.getenv("MYSQL_PASSWORD", ""),
    database=os.getenv("MYSQL_DB", "ragdb"),
    autocommit=False  # IMPORTANT for transactions
)

cursor = conn.cursor(buffered=True)

# -------------------------------------------------
# Create Chunks Table (Production Schema)
# -------------------------------------------------
cursor.execute("""
CREATE TABLE IF NOT EXISTS chunks (
    id INT AUTO_INCREMENT PRIMARY KEY,
    document VARCHAR(255) NOT NULL,
    chunk_id INT NOT NULL,
    text LONGTEXT NOT NULL,
    embedding LONGBLOB NOT NULL,
    UNIQUE(document, chunk_id)
)
""")

conn.commit()
