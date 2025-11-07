from typing import List, Dict, Any, Optional, Union
import numpy as np
import weaviate
from weaviate import WeaviateClient
from weaviate.collections import Collection
import weaviate.classes.config as wc
from weaviate.classes.config import Property, DataType
from vector.embedding import EmbeddingGenerator
from  weaviate.classes.query import MetadataQuery

class WeaviateEngine:
    def __init__(
            self,
            collection_name: str,
            embedding_generator: EmbeddingGenerator,
            client_params: Dict[str, Any] = None,
            weaviate_client: WeaviateClient = None,
    ):
        """
        Initialize the Weaviate vector store.

        :param collection_name: Name of the Weaviate collection
        :param embedding_generator: An instance of EmbeddingGenerator to generate embeddings
        :param client_params: Dictionary of parameters to pass to Weaviate client (used if weaviate_client is None)
        :param weaviate_client: Optional Weaviate client instance (if provided, client_params is ignored)
        """
        self.collection_name = collection_name
        self.embedding_generator = embedding_generator

        # Initialize Weaviate client
        if weaviate_client is not None:
            self.client = weaviate_client
        else:
            # Use default parameters if not provided
            if client_params is None:
                client_params = {
                    "http_host": "localhost",
                    "http_port": 8080,
                    "http_secure": False,
                    "grpc_host": "localhost",
                    "grpc_port": 50051,
                    "grpc_secure": False,
                }
            self.client = weaviate.connect_to_custom(
                skip_init_checks=False,
                **client_params
            )

        # Create collection if it doesn't exist
        if not self._collection_exists():
            self._create_collection()

    def _collection_exists(self) -> bool:
        """Check if collection exists in Weaviate."""
        try:
            collections = self.client.collections.list_all()
            collection_names = [c.lower() for c in collections]
            return self.collection_name in collection_names
        except Exception as e:
            print(f"Error checking collection existence: {e}")
            return False

    def _create_collection(self):
        """Create a new collection in Weaviate with text2vec-transformers vectorizer."""
        try:
            # Check if text2vec-transformers module is available
            # If so, configure it for auto-vectorization
            vectorizer_config = None
            try:
                # Try to use text2vec-transformers if available
                vectorizer_config = wc.Configure.Vectorizer.text2vec_transformers()
            except:
                # If not available, collection will be created without auto-vectorization
                # and we'll need to provide vectors manually
                pass
            
            self.client.collections.create(
                name=self.collection_name,
                vectorizer_config=vectorizer_config,  # Use text2vec-transformers if available
                # Define properties of metadata
                properties=[
                    wc.Property(
                        name="text",
                        data_type=wc.DataType.TEXT
                    ),
                    wc.Property(
                        name="title",
                        data_type=wc.DataType.TEXT,
                        skip_vectorization=True
                    ),
                    # Add additional properties for the document metadata
                    wc.Property(
                        name="name",
                        data_type=wc.DataType.TEXT,
                        skip_vectorization=True
                    ),
                    wc.Property(
                        name="city",
                        data_type=wc.DataType.TEXT,
                        skip_vectorization=True
                    ),
                    wc.Property(
                        name="link",
                        data_type=wc.DataType.TEXT,
                        skip_vectorization=True
                    ),
                ]
            )
        except Exception as e:
            print(f"Error creating collection: {e}")
            raise

    def upload_vectors(
            self,
            vectors: Union[np.ndarray, List[List[float]]],
            payload: List[Dict[str, Any]],
            batch_size: int = 100
    ):
        """
        Upload vectors and payload to the Weaviate collection.

        :param vectors: A numpy array or list of vectors to upload
        :param payload: A list of dictionaries containing the payload for each vector
        :param batch_size: Number of vectors to upload in a single batch
        """
        if not isinstance(vectors, np.ndarray):
            vectors = np.array(vectors)
        if len(vectors) != len(payload):
            raise ValueError("Vectors and payload must have the same length.")

        collection = self.client.collections.get(self.collection_name)

        # Process in batches
        for i in range(0, len(vectors), batch_size):
            batch_vectors = vectors[i:i + batch_size]
            batch_payload = payload[i:i + batch_size]

            try:
                with collection.batch.dynamic() as batch:
                    for idx, (properties, vector) in enumerate(zip(batch_payload, batch_vectors)):
                        # Separate text content and other metadata
                        text_content = properties.get('description',
                                                      '')  # Assuming 'description' is the main text field
                        metadata = {k: v for k, v in properties.items() if k != 'description'}

                        # Prepare the properties dictionary
                        properties_dict = {
                            "text": text_content,
                            "title": metadata.get('name', metadata.get('title', f'Object {idx}')),  # Use 'name' or 'title'
                            "name": metadata.get('name', ''),
                            "city": metadata.get('city', ''),
                            "link": metadata.get('link', ''),
                        }

                        # Add the object with properties and vector
                        batch.add_object(
                            properties=properties_dict,
                            vector=vector
                        )
            except Exception as e:
                print(f"Error uploading batch: {e}")
                raise

    def search(
            self,
            text: str,
            query_filter: Optional[Dict[str, Any]] = None,
            limit: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Search for the closest vectors in the collection based on the input text.

        :param text: The text query to search for
        :param query_filter: Optional filter to apply to the search
        :param limit: Number of closest results to return
        :return: List of payloads from the closest vectors
        """
        # Generate embedding for the query text
        vector = self.embedding_generator.generate_embedding(text)
        print(vector.shape)
        collection = self.client.collections.get(self.collection_name)

        # Prepare query arguments
        query_args = {
            "near_vector": vector,
            "limit": limit,
            "return_metadata": MetadataQuery(distance=True)
        }

        # Add filter if provided
        if query_filter:
            query_args["filter"] = query_filter

        results = collection.query.near_vector(**query_args)

            # Convert results to the same format
        payloads = []
        for obj in results.objects:
            # Extract all properties from the object
            payload = dict(obj.properties) if hasattr(obj.properties, '__dict__') else {}
            if not payload and hasattr(obj, 'properties'):
                # Fallback: try to access properties directly
                payload = {
                    'text': getattr(obj.properties, 'text', ''),
                    'name': getattr(obj.properties, 'name', ''),
                    'city': getattr(obj.properties, 'city', ''),
                    'link': getattr(obj.properties, 'link', ''),
                    'title': getattr(obj.properties, 'title', ''),
                }
            # Add distance metadata
            payload['_distance'] = obj.metadata.distance if hasattr(obj.metadata, 'distance') else None
            payloads.append(payload)

        return payloads


    def build_filter(self, conditions: List[Dict[str, Any]]) -> Any:
        """
        Build a Weaviate filter from a list of conditions.

        :param conditions: A list of conditions, where each condition is a dictionary with:
                         - key: The field name to filter on (e.g., "city", "name")
                         - match: The value to match
        :return: A Weaviate filter object
        """
        if not conditions:
            return None
        
        # Use Weaviate's filter API
        import weaviate.classes.query as wq
        
        filters = []
        for condition in conditions:
            key = condition.get("key")
            match_value = condition.get("match")
            if key and match_value is not None:
                # Build filter using Weaviate's filter API
                filter_condition = wq.Filter.by_property(key).equal(str(match_value))
                filters.append(filter_condition)
        
        if len(filters) == 1:
            return filters[0]
        elif len(filters) > 1:
            # Combine multiple filters with AND
            return wq.Filter.all_of(filters)
        else:
            return None