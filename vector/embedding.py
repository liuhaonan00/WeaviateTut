import os
from typing import List, Dict
from typing import Optional

import numpy as np
import requests
import torch
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from tenacity import retry, stop_after_attempt, wait_random_exponential
from transformers import AutoModel, AutoTokenizer

from .base import EmbeddingGenerator


class SentenceTransformerEmbedding(EmbeddingGenerator):
    def __init__(
            self,
            model_name_or_path: str = "sentence-transformers/multi-qa-mpnet-base-cos-v1",
            device: str = None
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(model_name_or_path, device=self.device)
        self.embedding_size = self.model.get_sentence_embedding_dimension()

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        return self.model.encode(texts, show_progress_bar=False)


class OpenAIEmbedding(EmbeddingGenerator):
    def __init__(
            self,
            api_key: Optional[str] = None,
            base_url: Optional[str] = None,
            embedding_model_name: str = "text-embedding-3-large"
    ):
        self.client = OpenAI(
            api_key=api_key or os.getenv("OPENAI_API_KEY"),
            base_url=base_url or os.getenv("OPENAI_BASE_URL")
        )
        self.model = embedding_model_name

    @retry(wait=wait_random_exponential(min=1, max=20), stop=stop_after_attempt(6))
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        texts = [text.replace("\n", " ") for text in texts]
        response = self.client.embeddings.create(
            model=self.model,
            input=texts,
            encoding_format="float"
        )
        return np.array([data.embedding for data in response.data])


class HuggingFaceEmbedding(EmbeddingGenerator):
    def __init__(
            self,
            model_name: str,
            device: str = None,
            trust_remote_code: bool = True
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code
        ).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model.eval()

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        encoded_input = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors='pt'
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**encoded_input)
            embeddings = outputs[0][:, 0]  # Use CLS token embeddings

        normalized_embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        return normalized_embeddings.cpu().numpy()


class ZhipuEmbedding(EmbeddingGenerator):
    def __init__(self, api_key: str = None, model: str = "embedding-2"):
        from zhipuai import ZhipuAI
        self.client = ZhipuAI(api_key=api_key or os.getenv("ZHIPUAI_API_KEY"))
        self.model = model

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        response = self.client.embeddings.create(
            model=self.model,
            input=texts
        )
        return np.array([data.embedding for data in response.data])


class DashscopeEmbedding(EmbeddingGenerator):
    def __init__(self, api_key: str = None, model: str = "text-embedding-v1"):
        import dashscope
        dashscope.api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        self.client = dashscope.TextEmbedding
        self.model = model

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        embeddings = []
        for text in texts:
            response = self.client.call(
                model=self.model,
                input=text
            )
            embeddings.append(response.output['embeddings'][0]['embedding'])
        return np.array(embeddings)


class CustomServerEmbedding(EmbeddingGenerator):
    """
    Implementation of EmbeddingGenerator that uses a remote embedding service.
    """

    def __init__(
            self,
            api_url: str = "http://10.208.63.29:6008/v1/embeddings",
            api_key: str = "sk-aaabbbcccdddeeefffggghhhiiijjjkkk",
            model_name: str = "bge-large-en-v1.5",
            timeout: int = 30,
            embedding_size=1024,
    ):
        """
        Initialize the CustomServerEmbedding.

        Args:
            api_url (str): URL of the embedding API
            api_key (str): API key for authentication
            model_name (str): Name of the model to use for embeddings
            timeout (int): Request timeout in seconds
        """
        self.api_url = api_url
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        self.model_name = model_name
        self.timeout = timeout
        # We don't know the embedding dimension until we make a request
        self.embedding_size = embedding_size

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts by sending a request to the embedding API.

        Args:
            texts (List[str]): List of text strings to generate embeddings for

        Returns:
            np.ndarray: Array of embeddings with shape (len(texts), embedding_dimension)
        """
        if not texts:
            return np.array([])

        payload = {
            "input": texts,
            "model": self.model_name
        }

        try:
            response = requests.post(
                self.api_url,
                headers=self.headers,
                json=payload,
                timeout=self.timeout
            )

            response.raise_for_status()  # Raise exception for HTTP errors

            data = response.json()

            # Extract embeddings from response
            embeddings = [item["embedding"] for item in data["data"]]

            # Set embedding size if not yet set
            if self.embedding_size is None and embeddings:
                self.embedding_size = len(embeddings[0])

            return np.array(embeddings)

        except requests.exceptions.RequestException as e:
            raise ConnectionError(f"Error connecting to embedding API: {str(e)}")
        except (KeyError, IndexError, ValueError) as e:
            raise ValueError(f"Error parsing embedding API response: {str(e)}")

    def get_token_usage(self, texts: List[str]) -> Dict[str, int]:
        """
        Get token usage statistics for a list of texts.

        Args:
            texts (List[str]): List of text strings to get token usage for

        Returns:
            Dict[str, int]: Dictionary with token usage statistics
        """
        if not texts:
            return {"prompt_tokens": 0, "total_tokens": 0}

        payload = {
            "input": texts,
            "model": self.model_name
        }

        try:
            response = requests.post(
                self.api_url,
                headers=self.headers,
                json=payload,
                timeout=self.timeout
            )

            response.raise_for_status()
            data = response.json()

            return data.get("usage", {"prompt_tokens": 0, "total_tokens": 0})

        except Exception:
            return {"prompt_tokens": 0, "total_tokens": 0}


class FlagModelEmbedding(EmbeddingGenerator):
    """
    Embedding generator using FlagEmbedding's FlagModel.
    FlagModel is a powerful embedding model, especially good for Chinese and English text.
    Supports models like BGE (BAAI General Embedding) series.
    """
    
    def __init__(
            self,
            model_name: str = "BAAI/bge-base-en-v1.5",
            query_instruction: str = "Represent this sentence for searching relevant passages:",
            use_fp16: bool = True,
            device: str = None
    ):
        """
        Initialize the FlagModelEmbedding.

        Args:
            model_name: Name or path of the FlagModel to use
            query_instruction: Instruction prefix for query texts (used for better search performance)
            use_fp16: Whether to use FP16 precision (faster, less memory)
            device: Device to run the model on ('cuda' or 'cpu'). If None, auto-detect.
        """
        # Try different import paths for FlagModel
        FlagModel = None
        try:
            from FlagEmbedding import FlagModel
        except ImportError:
            try:
                from FlagEmbedding.inference import FlagModel
            except ImportError:
                try:
                    from FlagEmbedding.inference.embedder import FlagModel
                except ImportError:
                    raise ImportError(
                        "FlagEmbedding is not installed. Please install it with: pip install FlagEmbedding"
                    )
        
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.query_instruction = query_instruction
        self.model_name = model_name
        
        # Initialize FlagModel with different parameter combinations
        # Different versions of FlagEmbedding may have different APIs
        try:
            # Try with query_instruction_for_retrieval parameter (newer versions)
            try:
                self.model = FlagModel(
                    model_name,
                    query_instruction_for_retrieval=query_instruction,
                    use_fp16=use_fp16
                )
            except TypeError:
                # Fallback: try without query_instruction_for_retrieval
                try:
                    self.model = FlagModel(
                        model_name,
                        use_fp16=use_fp16
                    )
                    # Store query_instruction for manual use if needed
                    self._manual_query_instruction = query_instruction
                except TypeError:
                    # Try with minimal parameters
                    self.model = FlagModel(model_name)
                    self._manual_query_instruction = query_instruction
        except Exception as e:
            raise ValueError(f"Failed to initialize FlagModel with {model_name}: {str(e)}")
        
        # Get embedding dimension
        # Try to get it by encoding a test string, but don't fail if it doesn't work
        self.embedding_size = None
        try:
            test_text = "test"
            test_embedding = self._encode_single_batch([test_text])
            if len(test_embedding.shape) > 1:
                self.embedding_size = test_embedding.shape[1]
            elif len(test_embedding.shape) == 1:
                self.embedding_size = test_embedding.shape[0]
            else:
                self.embedding_size = len(test_embedding)
        except Exception as e:
            # Default dimensions based on common models if encoding fails
            if "large" in model_name.lower():
                self.embedding_size = 1024
            elif "small" in model_name.lower():
                self.embedding_size = 384
            elif "base" in model_name.lower():
                self.embedding_size = 768
            else:
                # Generic default
                self.embedding_size = 768
    
    def _encode_single_batch(self, texts: List[str]) -> np.ndarray:
        """Internal method to encode texts, handling different API versions."""
        # Try encode method
        if hasattr(self.model, 'encode'):
            result = self.model.encode(texts)
        elif hasattr(self.model, 'encode_queries'):
            # Some versions have separate methods for queries and corpus
            result = self.model.encode_queries(texts)
        elif hasattr(self.model, 'encode_corpus'):
            result = self.model.encode_corpus(texts)
        else:
            raise ValueError("FlagModel does not have a recognized encode method")
        
        # Convert to numpy array
        if isinstance(result, torch.Tensor):
            result = result.cpu().numpy()
        elif not isinstance(result, np.ndarray):
            result = np.array(result)
        
        return result
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts.

        Args:
            texts: List of text strings to generate embeddings for

        Returns:
            np.ndarray: Array of embeddings with shape (len(texts), embedding_dimension)
        """
        if not texts:
            return np.array([])
        
        # FlagModel's encode method handles batch encoding automatically
        # Process in batches if the list is very long (to avoid memory issues)
        # For small lists, process all at once for better performance
        batch_size = 64
        if len(texts) <= batch_size:
            return self._encode_single_batch(texts)
        
        # Process in batches for large lists
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_embeddings = self._encode_single_batch(batch_texts)
            all_embeddings.append(batch_embeddings)
        
        # Concatenate all batches
        return np.vstack(all_embeddings)


class WeaviateText2VecEmbedding(EmbeddingGenerator):
    """
    Embedding generator that uses Weaviate's text2vec-transformers service.
    
    This class generates embeddings by leveraging Weaviate's auto-vectorization feature.
    It creates temporary objects in a temporary collection to obtain vectorized embeddings,
    then cleans up afterward.
    
    Note: This requires Weaviate to be configured with text2vec-transformers module.
    """
    
    def __init__(
            self,
            weaviate_client,
            temp_collection_name: str = "TempVectorizeCollection",
            embedding_size: int = 384
    ):
        """
        Initialize the WeaviateText2VecEmbedding.

        Args:
            weaviate_client: Weaviate client instance (required)
            temp_collection_name: Name for temporary collection used for vectorization
                               (must start with uppercase letter, cannot start with underscore)
            embedding_size: Dimension of embeddings (384 for multi-qa-MiniLM-L6-cos-v1)
        """
        if weaviate_client is None:
            raise ValueError("weaviate_client is required for WeaviateText2VecEmbedding")
        
        # Validate collection name - Weaviate requires names to start with uppercase letter
        if temp_collection_name and temp_collection_name[0].islower():
            # Convert to PascalCase if needed
            temp_collection_name = temp_collection_name[0].upper() + temp_collection_name[1:]
        elif temp_collection_name and temp_collection_name[0] == '_':
            # Remove leading underscores and capitalize
            temp_collection_name = temp_collection_name.lstrip('_')
            if temp_collection_name:
                temp_collection_name = temp_collection_name[0].upper() + temp_collection_name[1:] if len(temp_collection_name) > 1 else temp_collection_name.upper()
            else:
                temp_collection_name = "TempVectorizeCollection"
        
        self.client = weaviate_client
        self.temp_collection_name = temp_collection_name
        self.embedding_size = embedding_size
        self._temp_collection_created = False
    
    def _ensure_temp_collection(self):
        """Create a temporary collection for vectorization if it doesn't exist."""
        if self._temp_collection_created:
            return
        
        try:
            # Check if temp collection exists
            collections = self.client.collections.list_all()
            if self.temp_collection_name not in collections:
                # Create temp collection with vectorizer using the new vector_config API
                import weaviate.classes.config as wc

                vector_config_value = None

                # Prefer the newer Configure.Vector helper if available
                if hasattr(wc.Configure, "Vector") and hasattr(wc.Configure.Vector, "text2vec_transformers"):
                    try:
                        vector_config_value = wc.Configure.Vector.text2vec_transformers()
                    except Exception:
                        vector_config_value = None

                # Fall back to the legacy helper but still pass the result via vector_config
                if vector_config_value is None and hasattr(wc.Configure, "Vectorizer") and hasattr(wc.Configure.Vectorizer, "text2vec_transformers"):
                    try:
                        vector_config_value = wc.Configure.Vectorizer.text2vec_transformers()
                    except Exception:
                        vector_config_value = None

                # As a last resort, provide a minimal configuration
                if vector_config_value is None:
                    vector_config_value = {"vectorizer": "text2vec-transformers"}

                # Ensure the structure matches the new vector_config format (dict keyed by vector name)
                if isinstance(vector_config_value, dict) and "default" in vector_config_value:
                    vector_config = vector_config_value
                else:
                    vector_config = {"default": vector_config_value} if vector_config_value is not None else None

                create_kwargs = {
                    "name": self.temp_collection_name,
                    "properties": [
                        wc.Property(
                            name="text",
                            data_type=wc.DataType.TEXT
                        )
                    ]
                }

                if vector_config is not None:
                    create_kwargs["vector_config"] = vector_config

                self.client.collections.create(**create_kwargs)
            self._temp_collection_created = True
        except Exception as e:
            print(f"Warning: Could not create temp collection: {e}")
            raise
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings using Weaviate's text2vec-transformers service.

        Args:
            texts (List[str]): List of text strings to generate embeddings for

        Returns:
            np.ndarray: Array of embeddings with shape (len(texts), embedding_dimension)
        """
        if not texts:
            return np.array([])
        
        # Ensure temp collection exists
        self._ensure_temp_collection()
        
        collection = self.client.collections.get(self.temp_collection_name)
        embeddings = []
        uuids_to_delete = []
        
        try:
            # Create temporary objects one by one to get their vectors
            for text in texts:
                # Insert object
                uuid = collection.data.insert(
                    properties={"text": text}
                )
                uuids_to_delete.append(uuid)
                
                # Retrieve the object to get its vector
                obj = collection.query.fetch_object_by_id(uuid, include_vector=True)
                
                if obj:
                    # Extract vector from the object
                    # In Weaviate Python client v4+, vectors are accessed via obj.vector
                    vector = None
                    if hasattr(obj, 'vector'):
                        vector_data = obj.vector
                        if isinstance(vector_data, dict):
                            # Multiple vectors case - use 'default' or first one
                            vector = vector_data.get('default') or list(vector_data.values())[0]
                        elif isinstance(vector_data, list):
                            vector = vector_data
                    elif hasattr(obj, 'properties') and hasattr(obj.properties, 'vector'):
                        vector = obj.properties.vector
                    
                    if vector:
                        if isinstance(vector, list):
                            embeddings.append(vector)
                        else:
                            embeddings.append(list(vector) if hasattr(vector, '__iter__') else [vector])
                    else:
                        raise ValueError(f"Could not extract vector from object {uuid}")
            
            # Clean up: delete temporary objects
            for uuid in uuids_to_delete:
                try:
                    collection.data.delete_by_id(uuid)
                except Exception as cleanup_error:
                    # Log but don't fail on cleanup errors
                    print(f"Warning: Failed to delete temp object {uuid}: {cleanup_error}")
                    
        except Exception as e:
            # If something goes wrong, try to clean up
            try:
                for uuid in uuids_to_delete:
                    try:
                        collection.data.delete_by_id(uuid)
                    except:
                        pass
            except:
                pass
            raise ConnectionError(f"Error generating embeddings via Weaviate: {str(e)}")
        
        if len(embeddings) != len(texts):
            raise ValueError(f"Expected {len(texts)} embeddings, but got {len(embeddings)}")
        
        embeddings_array = np.array(embeddings)
        if len(embeddings_array) > 0:
            self.embedding_size = embeddings_array.shape[1]
        
        return embeddings_array

    # --- Query utilities -------------------------------------------------

    def supports_near_text(self) -> bool:
        """Indicate that this embedding generator can delegate queries to near_text."""
        return True

    def search_with_near_text(
            self,
            collection,
            text: str,
            limit: int,
            query_filter
    ):
        """Execute a near_text search using Weaviate's query pipeline."""
        query_kwargs = {
            "query": text,
            "limit": limit,
            "return_metadata": MetadataQuery(distance=True)
        }

        if query_filter is not None:
            query_kwargs["filters"] = query_filter

        return collection.query.near_text(**query_kwargs)


class EmbeddingFactory:
    """
    工厂类，用于创建和管理不同类型的嵌入生成器。
    支持OpenAI、SentenceTransformer、HuggingFace、Zhipu、Dashscope和FlagModel等多种嵌入模型。
    """

    @staticmethod
    def create_embedding_generator(
            embedding_type: str,
            **kwargs
    ) -> EmbeddingGenerator:
        """
        根据指定的嵌入类型创建相应的嵌入生成器实例。

        Args:
            embedding_type (str): 嵌入生成器类型，可选值包括：
                                 'openai', 'sentence_transformer', 'huggingface',
                                 'zhipu', 'dashscope', 'flag_model'
            **kwargs: 传递给具体嵌入生成器构造函数的参数

        Returns:
            EmbeddingGenerator: 创建的嵌入生成器实例

        Raises:
            ValueError: 当指定的嵌入类型不受支持时
        """
        embedding_type = embedding_type.lower()

        if embedding_type == 'openai':
            return OpenAIEmbedding(
                api_key=kwargs.get('api_key'),
                base_url=kwargs.get('base_url'),
                embedding_model_name=kwargs.get('model_name', 'text-embedding-3-large')
            )
        elif embedding_type == 'sentence_transformer':
            return SentenceTransformerEmbedding(
                model_name_or_path=kwargs.get('model_name', 'sentence-transformers/multi-qa-mpnet-base-cos-v1'),
                device=kwargs.get('device')
            )
        elif embedding_type == 'huggingface':
            if 'model_name' not in kwargs:
                raise ValueError("必须为HuggingFace嵌入提供'model_name'参数")
            return HuggingFaceEmbedding(
                model_name=kwargs['model_name'],
                device=kwargs.get('device'),
                trust_remote_code=kwargs.get('trust_remote_code', True)
            )
        elif embedding_type == 'zhipu':
            return ZhipuEmbedding(
                api_key=kwargs.get('api_key'),
                model=kwargs.get('model_name', 'embedding-2')
            )
        elif embedding_type == 'dashscope':
            return DashscopeEmbedding(
                api_key=kwargs.get('api_key'),
                model=kwargs.get('model_name', 'text-embedding-v1')
            )
        elif embedding_type == 'flag_model':
            return FlagModelEmbedding(
                model_name=kwargs.get('model_name', 'BAAI/bge-base-en-v1.5'),
                query_instruction=kwargs.get('query_instruction',
                                             'Represent this sentence for searching relevant passages:'),
                use_fp16=kwargs.get('use_fp16', True),
                device=kwargs.get('device')
            )
        else:
            raise ValueError(f"不支持的嵌入类型: {embedding_type}")

    @staticmethod
    def get_available_embedding_types() -> List[str]:
        """
        获取所有可用的嵌入类型。

        Returns:
            List[str]: 可用嵌入类型列表
        """
        return [
            'openai',
            'sentence_transformer',
            'huggingface',
            'zhipu',
            'dashscope',
            'flag_model'
        ]