# Representação imutável de fórmulas proposicionais de Łukasiewicz.
# Fórmulas podem ser compartilhadas via FormulaFactory (hash-consing).
# O método to_dag() exporta um grafo real, identificando subfórmulas estruturalmente iguais mesmo quando criadas em objetos diferentes.

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Mapping

# Interface comum a todos os tipos de fórmula.
class Formula:
    # Devolve o conjunto das variáveis proposicionais.
    def vars(self) -> set[str]:
        result: set[str] = set()
        seen: set[Formula] = set()
        pending: list[Formula] = [self]

        # Percorre a fórmula iterativamente, evitando visitar nós repetidos.
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            if isinstance(current, Var):
                result.add(current.name)
            elif isinstance(current, Not):
                pending.append(current.sub)
            elif isinstance(current, Imp):
                pending.extend((current.left, current.right))
            else:
                raise TypeError(f"Tipo de fórmula não suportado: {type(current)}")

        return result

    # Substituição simultânea das variáveis de `subs`.
    # Os termos inseridos não são novamente substituídos. A operação compartilha as subfórmulas iguais na estrutura resultante.
    def substitute(
        self,
        subs: Mapping[str, Formula],
        *,
        factory: FormulaFactory | None = None,
    ) -> Formula:
        builder = factory if factory is not None else FormulaFactory()
        memo: dict[Formula, Formula] = {}

        def walk(node: Formula) -> Formula:
            if node in memo:
                return memo[node]
            if isinstance(node, Var):
                replacement = subs.get(node.name, node)
                if not isinstance(replacement, Formula):
                    raise TypeError(f"A substituição de {node.name!r} não é uma fórmula")
                result = builder.intern(replacement)
            elif isinstance(node, Not):
                result = builder.not_(walk(node.sub))
            elif isinstance(node, Imp):
                result = builder.imp(walk(node.left), walk(node.right))
            else:
                raise TypeError(f"Tipo de fórmula não suportado: {type(node)}")

            memo[node] = result

            return result

        return walk(self)

    # Exporta DAG estrutural de maneira determinística, em formato JSON-friendly.
    # nodes: IDs inteiros em ordem topológica (filhos antes dos pais);
    # edges: arestas dirigidas do operador para seus argumentos;
    # role: preserva as posições de argumentos (left, right, operand).
    # Arestas repetidas são intencionais: em Imp(f, f), as duas posições apontam para o mesmo nó, com rótulos diferentes.
    def to_dag(self) -> dict:
        nodes: list[dict] = []
        edges: list[dict] = []
        ids: dict[Formula, int] = {}

        def visit(node: Formula) -> int:
            if node in ids:
                return ids[node]
            children: list[tuple[str, int]] = []
            if isinstance(node, Var):
                description = {"type": "var", "name": node.name}
            elif isinstance(node, Not):
                children.append(("operand", visit(node.sub)))
                description = {"type": "not"}
            elif isinstance(node, Imp):
                children.append(("left", visit(node.left)))
                children.append(("right", visit(node.right)))
                description = {"type": "imp"}
            else:
                raise TypeError(f"Tipo de fórmula não suportado: {type(node)}")

            # Os filhos são visitados antes do nó atual, produzindo IDs topológicos.
            node_id = len(nodes)
            ids[node] = node_id
            nodes.append({"id": node_id, **description})

            for role, child_id in children:
                edges.append({
                    "source": node_id,
                    "target": child_id,
                    "role": role,
                })

            return node_id

        root = visit(self)

        return {"root": root, "nodes": nodes, "edges": edges}

# Variável proposicional.
@dataclass(frozen=True, slots=True)
class Var(Formula):
    name: str
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("O nome de uma variável deve ser uma string não vazia")
        object.__setattr__(self, "_cached_hash", hash(("var", self.name)))

    def __hash__(self) -> int:
        return self._cached_hash

    def __str__(self) -> str:
        return self.name

# Negação de uma fórmula.
@dataclass(frozen=True, slots=True)
class Not(Formula):
    sub: Formula
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.sub, Formula):
            raise TypeError("O argumento de Not deve ser uma fórmula")
        object.__setattr__(self, "_cached_hash", hash(("not", self.sub)))

    def __hash__(self) -> int:
        return self._cached_hash

    def __str__(self) -> str:
        return f"¬{self.sub}"

# Implicação: left → right (a ordem importa).
@dataclass(frozen=True, slots=True)
class Imp(Formula):
    left: Formula
    right: Formula
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.left, Formula) or not isinstance(self.right, Formula):
            raise TypeError("Ambos os argumentos de Imp devem ser fórmulas")
        object.__setattr__(
            self,
            "_cached_hash",
            hash(("imp", self.left, self.right)),
        )

    def __hash__(self) -> int:
        return self._cached_hash

    def __str__(self) -> str:
        return f"({self.left} → {self.right})"

# Construtor canônico de fórmulas (*hash-consing*) por projeto/experimento.
# Duas fórmulas estruturalmente iguais criadas na mesma fábrica são o mesmo objeto (`is`). Para liberar memória, descarte a fábrica quando
# terminar o experimento; não há cache global.
class FormulaFactory:
    def __init__(self) -> None:
        self._pool: dict[Formula, Formula] = {}

    def _intern(self, node: Formula) -> Formula:
        existing = self._pool.get(node)
        if existing is not None:
            return existing
        self._pool[node] = node

        return node

    def var(self, name: str) -> Var:
        return self._intern(Var(name))

    def not_(self, sub: Formula) -> Not:
        return self._intern(Not(self.intern(sub)))

    def imp(self, left: Formula, right: Formula) -> Imp:
        return self._intern(
            Imp(self.intern(left), self.intern(right))
        )

    # Importa uma fórmula externa, reaproveitando as já armazenadas.
    def intern(self, node: Formula) -> Formula:
        existing = self._pool.get(node)
        if existing is not None:
            return existing
        if isinstance(node, Var):
            return self.var(node.name)
        if isinstance(node, Not):
            return self.not_(node.sub)
        if isinstance(node, Imp):
            return self.imp(node.left, node.right)
        raise TypeError(f"Tipo de fórmula não suportado: {type(node)}")

    # Número de subfórmulas distintas atualmente armazenadas.
    @property
    def unique_nodes(self) -> int:
        return len(self._pool)