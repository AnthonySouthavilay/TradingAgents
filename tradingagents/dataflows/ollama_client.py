import requests
import json
from typing import Optional, Dict, Any, Generator
import socket


class OllamaClient:
    """
    Client for communicating with Ollama API.
    Automatically detects if running locally or remotely.
    """
    
    def __init__(self, desktop_ip: Optional[str] = None, port: int = 11434):
        """
        Initialize the Ollama client.
        
        Args:
            desktop_ip: IP address of your desktop (for laptop usage)
            port: Ollama port (default: 11434 from docker-compose)
        """
        self.port = port
        self.desktop_ip = desktop_ip
        self.base_url = self._determine_base_url()
        
    def _determine_base_url(self) -> str:
        """
        Determine which Ollama instance to connect to.
        Tries localhost first, then desktop IP if provided.
        """
        # Try localhost first (desktop usage)
        localhost_url = f"http://localhost:{self.port}"
        if self._test_connection(localhost_url):
            print(f"✓ Connected to local Ollama at {localhost_url}")
            return localhost_url
        
        # Try desktop IP (laptop usage)
        if self.desktop_ip:
            desktop_url = f"http://{self.desktop_ip}:{self.port}"
            if self._test_connection(desktop_url):
                print(f"✓ Connected to remote Ollama at {desktop_url}")
                return desktop_url
        
        # Default to localhost and let it fail later with clear error
        print(f"⚠ Warning: Could not verify connection to Ollama")
        return localhost_url
    
    def _test_connection(self, url: str, timeout: int = 2) -> bool:
        """Test if Ollama is accessible at the given URL."""
        try:
            response = requests.get(f"{url}/api/tags", timeout=timeout)
            return response.status_code == 200
        except (requests.ConnectionError, requests.Timeout):
            return False
    
    def list_models(self) -> list:
        """
        List all available models.
        
        Returns:
            List of model dictionaries with 'name', 'size', and 'modified_at'
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
            data = response.json()
            print(f"DEBUG - API Response: {data}")  # Debug output
            return data.get('models', [])
        except Exception as e:
            print(f"Error listing models: {e}")
            import traceback
            traceback.print_exc()
            return []
    
    def list_model_names(self) -> list:
        """
        List just the model names.
        
        Returns:
            List of model name strings
        """
        models = self.list_models()
        return [model['name'] for model in models]
    
    def generate(
        self,
        prompt: str,
        model: str = "llama2",
        stream: bool = False,
        temperature: float = 0.7,
        context_length: int = 8192,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generate a response from the model.
        
        Args:
            prompt: The prompt to send to the model
            model: Model name (default: llama2)
            stream: Whether to stream the response
            temperature: Sampling temperature (0.0 to 1.0)
            context_length: Maximum context length
            **kwargs: Additional parameters for Ollama API
            
        Returns:
            Response dictionary with 'response' key for non-streaming,
            or generator for streaming
        """
        url = f"{self.base_url}/api/generate"
        
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": stream,
            "options": {
                "temperature": temperature,
                "num_ctx": context_length,
                **kwargs
            }
        }
        
        try:
            if stream:
                return self._stream_generate(url, payload)
            else:
                response = requests.post(url, json=payload)
                response.raise_for_status()
                return response.json()
        except Exception as e:
            return {"error": str(e)}
    
    def _stream_generate(self, url: str, payload: Dict) -> Generator:
        """Handle streaming responses."""
        try:
            with requests.post(url, json=payload, stream=True) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if line:
                        yield json.loads(line)
        except Exception as e:
            yield {"error": str(e)}
    
    def chat(
        self,
        messages: list,
        model: str = "llama2",
        stream: bool = False,
        temperature: float = 0.7,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Chat with the model using conversation history.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
                     Example: [{"role": "user", "content": "Hello!"}]
            model: Model name
            stream: Whether to stream the response
            temperature: Sampling temperature
            **kwargs: Additional parameters
            
        Returns:
            Response dictionary
        """
        url = f"{self.base_url}/api/chat"
        
        payload = {
            "model": model,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": temperature,
                **kwargs
            }
        }
        
        try:
            if stream:
                return self._stream_chat(url, payload)
            else:
                response = requests.post(url, json=payload)
                response.raise_for_status()
                return response.json()
        except Exception as e:
            return {"error": str(e)}
    
    def _stream_chat(self, url: str, payload: Dict) -> Generator:
        """Handle streaming chat responses."""
        try:
            with requests.post(url, json=payload, stream=True) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if line:
                        yield json.loads(line)
        except Exception as e:
            yield {"error": str(e)}
    
    def get_local_ip(self) -> str:
        """
        Get the local IP address of this machine.
        Useful for finding your desktop IP for laptop connection.
        """
        try:
            # Create a socket to determine local IP
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            local_ip = s.getsockname()[0]
            s.close()
            return local_ip
        except Exception:
            return "Unable to determine IP"


# def main():
#     """Example usage of the OllamaClient."""
    
#     # For desktop: just create client with no arguments
#     # For laptop: provide your desktop's IP address
#     # Example: client = OllamaClient(desktop_ip="192.168.1.100")
    
#     client = OllamaClient()
    
#     # Print local IP (useful for setting up laptop connection)
#     print(f"\nYour local IP: {client.get_local_ip()}")
#     print("Use this IP on your laptop to connect to desktop Ollama\n")
    
#     # List available models
#     print("Available models:")
#     models = client.list_models()
#     for model in models:
#         size_gb = model['size'] / (1024**3)
#         print(f"  - {model['name']} ({size_gb:.2f} GB)")
    
#     if not models:
#         print("No models found. Pull a model first:")
#         print("  docker exec -it ollama ollama pull llama2")
#         return
    
#     # Use the first model for examples
#     model_name = models[0]['name']
    
#     # Example 1: Simple generation
#     print("\n" + "="*50)
#     print("Example 1: Simple Generation")
#     print("="*50)
    
#     result = client.generate(
#         prompt="What is the capital of France?",
#         model=model_name,
#         temperature=0.7
#     )
    
#     if "error" in result:
#         print(f"Error: {result['error']}")
#     else:
#         print(f"Response: {result.get('response', 'No response')}")
    
#     # Example 2: Streaming generation
#     print("\n" + "="*50)
#     print("Example 2: Streaming Generation")
#     print("="*50)
    
#     print("Streaming response: ", end="", flush=True)
#     for chunk in client.generate(
#         prompt="Count from 1 to 5.",
#         model=model_name,
#         stream=True
#     ):
#         if "error" in chunk:
#             print(f"\nError: {chunk['error']}")
#             break
#         if "response" in chunk:
#             print(chunk["response"], end="", flush=True)
#     print()  # New line after streaming
    
#     # Example 3: Chat with conversation history
#     print("\n" + "="*50)
#     print("Example 3: Chat with History")
#     print("="*50)
    
#     messages = [
#         {"role": "user", "content": "Hello! My name is Alice."},
#         {"role": "assistant", "content": "Hello Alice! Nice to meet you."},
#         {"role": "user", "content": "What's my name?"}
#     ]
    
#     result = client.chat(messages=messages, model=model_name)
    
#     if "error" in result:
#         print(f"Error: {result['error']}")
#     else:
#         print(f"Response: {result.get('message', {}).get('content', 'No response')}")


# if __name__ == "__main__":
#     main()