import asyncio
import weaviate
from weaviate.classes.init import Auth
import os



if __name__ == '__main__':
    client = weaviate.connect_to_local()

    print(client.is_ready())

    client.close()