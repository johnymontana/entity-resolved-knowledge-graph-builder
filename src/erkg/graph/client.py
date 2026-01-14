"""Neo4j database client for connection management."""

import logging
from contextlib import contextmanager
from typing import Any, Generator, Optional

from erkg.config import Neo4jConfig

try:
    from neo4j import Driver, GraphDatabase, Session
except ImportError:
    Driver = None  # type: ignore
    GraphDatabase = None  # type: ignore
    Session = None  # type: ignore

logger = logging.getLogger(__name__)


class Neo4jClient:
    """Manages Neo4j database connections.

    Provides connection pooling and session management for Neo4j
    database operations.

    Example:
        >>> config = Neo4jConfig(
        ...     uri="bolt://localhost:7687",
        ...     username="neo4j",
        ...     password="password"
        ... )
        >>> with Neo4jClient(config) as client:
        ...     with client.session() as session:
        ...         result = session.run("MATCH (n) RETURN count(n)")
    """

    def __init__(self, config: Optional[Neo4jConfig] = None):
        """Initialize the client.

        Args:
            config: Neo4j configuration. If None, uses defaults.
        """
        if GraphDatabase is None:
            raise ImportError("neo4j driver is required. Install it with: pip install neo4j")

        self.config = config or Neo4jConfig()
        self._driver: Optional[Any] = None

    @property
    def driver(self) -> Any:
        """Get or create the Neo4j driver."""
        if self._driver is None:
            logger.info(f"Connecting to Neo4j at {self.config.uri}")
            self._driver = GraphDatabase.driver(
                self.config.uri,
                auth=(self.config.username, self.config.password),
            )
        return self._driver

    @contextmanager
    def session(self, **kwargs: Any) -> Generator[Any, None, None]:
        """Create a session context manager.

        Args:
            **kwargs: Additional arguments passed to driver.session().

        Yields:
            Neo4j session.
        """
        if "database" not in kwargs:
            kwargs["database"] = self.config.database

        session = self.driver.session(**kwargs)
        try:
            yield session
        finally:
            session.close()

    def verify_connectivity(self) -> bool:
        """Verify the database connection is working.

        Returns:
            True if connection is successful, False otherwise.
        """
        try:
            self.driver.verify_connectivity()
            logger.info("Neo4j connection verified successfully")
            return True
        except Exception as e:
            logger.error(f"Neo4j connection failed: {e}")
            return False

    def get_server_info(self) -> dict[str, Any]:
        """Get information about the Neo4j server.

        Returns:
            Dictionary with server version and other info.
        """
        with self.session() as session:
            result = session.run("CALL dbms.components()")
            record = result.single()
            if record:
                return {
                    "name": record["name"],
                    "versions": record["versions"],
                    "edition": record["edition"],
                }
            return {}

    def execute_query(
        self,
        query: str,
        parameters: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        """Execute a Cypher query and return results.

        Args:
            query: Cypher query string.
            parameters: Query parameters.

        Returns:
            List of result records as dictionaries.
        """
        with self.session() as session:
            result = session.run(query, parameters or {})
            return [dict(record) for record in result]

    def close(self) -> None:
        """Close the database connection."""
        if self._driver:
            logger.info("Closing Neo4j connection")
            self._driver.close()
            self._driver = None

    def __enter__(self) -> "Neo4jClient":
        return self

    def __exit__(
        self,
        exc_type: Any,
        exc_val: Any,
        exc_tb: Any,
    ) -> None:
        self.close()
