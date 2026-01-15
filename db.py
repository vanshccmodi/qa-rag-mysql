import mysql.connector
import os

conn = mysql.connector.connect(
    host=os.getenv("MYSQL_HOST", "localhost"),
    port=int(os.getenv("MYSQL_PORT", 3306)),
    user=os.getenv("MYSQL_USER", "root"),
    password=os.getenv("MYSQL_PASSWORD", ""),
    database=os.getenv("MYSQL_DB", "ragdb")
)

cursor = conn.cursor()

# Create table
cursor.execute("""
CREATE TABLE IF NOT EXISTS chunks (
    id INT AUTO_INCREMENT PRIMARY KEY,
    document VARCHAR(255),
    chunk_id INT,
    text LONGTEXT,
    embedding LONGTEXT,
    content_hash CHAR(64)
)
""")

# Create index (run once)
try:
    cursor.execute(
        "CREATE INDEX idx_content_hash ON chunks (content_hash)"
    )
except mysql.connector.Error:
    # Index already exists → ignore safely
    pass

conn.commit()
