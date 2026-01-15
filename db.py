from mysql.connector import pooling
import os

dbconfig = {
    "host": os.getenv("MYSQL_HOST", "localhost"),
    "port": int(os.getenv("MYSQL_PORT", 3306)),
    "user": os.getenv("MYSQL_USER", "root"),
    "password": os.getenv("MYSQL_PASSWORD", ""),
    "database": os.getenv("MYSQL_DB", "ragdb")
}

# Create a connection pool
cnxpool = pooling.MySQLConnectionPool(pool_name="rag_pool",
                                      pool_size=5,
                                      **dbconfig)

def get_db_connection():
    return cnxpool.get_connection()

# Initialize API: Check if table exists (using a temporary connection)
try:
    conn = cnxpool.get_connection()
    cursor = conn.cursor()
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS chunks (
        id INT AUTO_INCREMENT PRIMARY KEY,
        document VARCHAR(255),
        chunk_id INT,
        text LONGTEXT,
        embedding LONGTEXT
    )
    """)
    conn.commit()
    cursor.close()
    conn.close()
except Exception as e:
    print(f"Error initializing database: {e}")
