import asyncio
import aiohttp
from typing import List, Dict, Optional

class AsyncOllamaClient:
    """
    An asynchronous client to interact with Ollama API.
    
    Args:
        localhost_url (str): URL of the local Ollama server.
        desktop_ip (Optional[str]): IP address of the remote Ollama server.
        port (int): Port number for the Ollama server.
    """
    def __init__(self, localhost_url: str = "http://localhost:11434", desktop_ip: Optional[str] = None, port: int = 11434):
        self.localhost_url = localhost_url
        self.desktop_ip = desktop_ip
        self.port = port
        self.base_url: Optional[str] = None

    async def _test_connection(self, url: str, timeout: int = 2) -> bool:
        """
        Test if Ollama is accessible at the given URL.

        Args:
            url (str): The URL to test.
            timeout (int): Timeout in seconds for the connection test.

        Returns:
            bool: True if the server is accessible, False otherwise.
        """
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{url}/api/tags", timeout=timeout) as response:
                    return response.status == 200
        except (aiohttp.ClientError, asyncio.TimeoutError):
            return False

    async def connect(self) -> str:
        """
        Connect to Ollama and determine the base URL.

        Returns:
            str: The base URL of the connected Ollama server.
        """
        # Try localhost first
        if await self._test_connection(self.localhost_url):
            print(f"✓ Connected to local Ollama at {self.localhost_url}")
            self.base_url = self.localhost_url
            return self.localhost_url

        # Try desktop IP (laptop usage)
        if self.desktop_ip:
            remote_url = f"http://{self.desktop_ip}:{self.port}"
            if await self._test_connection(remote_url):
                print(f"✓ Connected to remote Ollama at {remote_url}")
                self.base_url = remote_url
                return remote_url

        # Default to localhost and let it fail later with clear error
        print(f"⚠ Warning: Could not verify connection to Ollama")
        self.base_url = self.localhost_url
        return self.localhost_url

    async def _fetch_json(self, url: str) -> Optional[Dict]:
        """
        Fetch JSON data from the given URL.

        Args:
            url (str): The URL to fetch data from.

        Returns:
            Optional[Dict]: The fetched JSON data or None if an error occurred.
        """
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url) as response:
                    response.raise_for_status()
                    return await response.json()
        except Exception as e:
            print(f"Error fetching JSON from {url}: {e}")
            import traceback
            traceback.print_exc()
            return None

    async def list_models(self) -> List[Dict]:
        """
        List all available models.

        Returns:
            List[Dict]: A list of model dictionaries.
        """
        url = f"{self.base_url}/api/tags"
        data = await self._fetch_json(url)
        return data.get('models', []) if data else []

    async def list_model_names(self) -> List[str]:
        """
        List just the model names.

        Returns:
            List[str]: A list of model names.
        """
        models = await self.list_models()
        return [model['name'] for model in models]

    async def _generate_streamed_response(self, url: str, params: Dict) -> Optional[Dict]:
        """
        Generate a streamed response from Ollama.

        Args:
            url (str): The URL to send the request to.
            params (Dict): Parameters for the POST request.

        Returns:
            Optional[Dict]: The generated response or an error dictionary.
        """
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=params) as response:
                    if not response.ok:
                        error_message = await response.text()
                        return {"error": f"Failed to generate: {response.status} - {error_message}"}

                    chunks = []
                    while True:
                        chunk = await response.content.read(1024)
                        if not chunk:
                            break
                        chunks.append(chunk.decode('utf-8'))
                    return {"response": "".join(chunks)}
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            return {"error": f"Request failed: {e}"}

    async def _generate_non_streamed_response(self, url: str, params: Dict) -> Optional[Dict]:
        """
        Generate a non-streamed response from Ollama.

        Args:
            url (str): The URL to send the request to.
            params (Dict): Parameters for the POST request.

        Returns:
            Optional[Dict]: The generated response or an error dictionary.
        """
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=params) as response:
                    if not response.ok:
                        error_message = await response.text()
                        return {"error": f"Failed to generate: {response.status} - {error_message}"}

                    data = await response.json()
                    return data
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            return {"error": f"Request failed: {e}"}

    async def generate(
        self,
        prompt: str,
        model: str = "llama2",
        temperature: float = 0.7,
        stream: bool = False
    ) -> Dict:
        """
        Generate a response from Ollama.

        Args:
            prompt (str): The input prompt for the model.
            model (str): The name of the model to use.
            temperature (float): The randomness of the generated output.
            stream (bool): Whether to generate the response in a streamed fashion.

        Returns:
            Dict: The generated response or an error dictionary.
        """
        url = f"{self.base_url}/api/generate"
        params = {
            'prompt': prompt,
            'model': model,
            'temperature': temperature,
            'stream': stream
        }

        if stream:
            return await self._generate_streamed_response(url, params)
        else:
            return await self._generate_non_streamed_response(url, params)

# Example usage
async def main():
    client = AsyncOllamaClient(desktop_ip="192.168.0.100")
    await client.connect()

    models = await client.list_models()
    model_names = await client.list_model_names()

    # Use the first model for examples
    if model_names:
        model_name = model_names[0]

        # Example 1: Simple generation
        print("\n" + "="*50)
        print("Example 1: Simple Generation")
        print("="*50)

        result = await client.generate(
            prompt="What is the capital of France?",
            model=model_name,
            temperature=0.7
        )

        if "error" in result:
            print(f"Error: {result['error']}")
        else:
            print(f"Response: {result.get('response', 'No response')}")

        # Example 2: Streaming generation
        print("\n" + "="*50)
        print("Example 2: Streaming Generation")
        print("="*50)

        print("Streaming response: ", end="", flush=True)
        streaming_result = await client.generate(
            prompt="Count from 1 to 5.",
            model=model_name,
            stream=True
        )

        if "error" in streaming_result:
            print(f"\nError: {streaming_result['error']}")
        else:
            print(streaming_result.get('response', 'No response'))

# Run the example usage
if __name__ == "__main__":
    asyncio.run(main())