
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, PyMongoError
from bson import ObjectId
from datetime import datetime, timezone






MONGO_URI = "mongodb://localhost:27017/"

DATABASE_NAME = "gotisheel_traffic"
COLLECTION_NAME = "violations"






try:

    client = MongoClient(
        MONGO_URI,
        serverSelectionTimeoutMS=5000
    )


    client.admin.command("ping")

    print("MongoDB connected successfully!")

    database = client[DATABASE_NAME]

    violations_collection = database[COLLECTION_NAME]

except ConnectionFailure as error:

    print("MongoDB connection failed:", error)

    client = None
    database = None
    violations_collection = None






def insert_violation(event_data):

    if violations_collection is None:
        raise ConnectionError("MongoDB is not connected.")

    try:

        event = event_data.copy()


        if "timestamp" not in event:
            event["timestamp"] = datetime.now(timezone.utc)

        result = violations_collection.insert_one(event)

        print("Violation stored successfully!")
        print("Inserted ID:", result.inserted_id)

        return str(result.inserted_id)

    except PyMongoError as error:

        print("Error inserting violation:", error)

        return None






def get_all_violations(limit=100):

    if violations_collection is None:
        raise ConnectionError("MongoDB is not connected.")

    try:

        records = list(
            violations_collection.find()
            .sort("_id", -1)
            .limit(limit)
        )

        for record in records:
            record["_id"] = str(record["_id"])

        return records

    except PyMongoError as error:

        print("Error retrieving violations:", error)

        return []






def get_violation_by_id(violation_id):

    if violations_collection is None:
        raise ConnectionError("MongoDB is not connected.")

    try:

        if not ObjectId.is_valid(violation_id):
            return None

        record = violations_collection.find_one({
            "_id": ObjectId(violation_id)
        })

        if record:
            record["_id"] = str(record["_id"])

        return record

    except PyMongoError as error:

        print("Error retrieving violation:", error)

        return None






def get_violation_count():

    if violations_collection is None:
        raise ConnectionError("MongoDB is not connected.")

    try:

        return violations_collection.count_documents({})

    except PyMongoError as error:

        print("Error counting violations:", error)

        return 0






def close_connection():

    if client is not None:
        client.close()
        print("MongoDB connection closed.")
