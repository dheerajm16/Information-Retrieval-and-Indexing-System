from typing import List, Tuple, Union, Deque
from collections import deque

# --- 1. ABSTRACT SYNTAX TREE (AST) NODE ---
class QueryNode:
    """A node in the Abstract Syntax Tree for a boolean query."""
    def __init__(self, operator: str, 
                 left: Union['QueryNode', str, None] = None, 
                 right: Union['QueryNode', str, None] = None):
        self.operator = operator.upper()
        self.left = left
        self.right = right

    def __repr__(self):
        # A helper for visualizing the tree (e.g., for debugging)
        if self.operator in ('AND', 'OR'):
            return f"({repr(self.left)} {self.operator} {repr(self.right)})"
        if self.operator == 'NOT':
            return f"({self.operator} {repr(self.left)})"
        # Base case: TERM or PHRASE
        return f"{self.operator}({self.left})"

# --- 2. TOKENIZER ---
# This function (from your file) is the *first step* (input).
def tokenize_query(query: str) -> List[Union[str, Tuple[str, str]]]:
    """
    Tokenizes a query string, treating operators, parentheses, 
    and quoted phrases separately.
    """
    tokens = []
    i = 0
    query_upper = query.upper() # Use uppercase for operator matching
    
    while i < len(query):
        char = query[i]
        
        # 1. Handle Phrase Queries ("...")
        if char == '"':
            end = query.find('"', i + 1)
            if end == -1: 
                # Error: No closing quote. Treat as a single term.
                j = i + 1
                while j < len(query) and query[j].isalnum(): j += 1
                term = query[i+1:j].lower().strip()
                if term: tokens.append(('TERM', term))
                i = j
                continue
                
            # Valid phrase found
            phrase = query[i+1:end].lower().strip() # Store phrase content lowercase
            tokens.append(('PHRASE', phrase))
            i = end + 1
            continue
            
        # 2. Handle Operators
        if char.isalpha():
            if query_upper[i:i+3] == 'AND':
                tokens.append('AND')
                i += 3
            elif query_upper[i:i+2] == 'OR':
                tokens.append('OR')
                i += 2
            elif query_upper[i:i+3] == 'NOT':
                tokens.append('NOT')
                i += 3
            else:
                # Simple term (non-operator)
                j = i
                while j < len(query) and query[j].isalnum():
                    j += 1
                term = query[i:j].lower().strip()
                if term: tokens.append(('TERM', term))
                i = j
                continue
        # 3. Handle Parentheses
        elif char in '()':
            tokens.append(char)
            i += 1
        # 4. Skip whitespace
        else:
            i += 1
    
    return [t for t in tokens if t != '']

# --- 3. PARSER (SHUNTING-YARD & AST BUILDER) ---

class QueryParser:
    """
    A query parser that converts an infix boolean query string into
    an Abstract Syntax Tree (AST) using the Shunting-yard algorithm.
    
    Operator Precedence:
    1. PHRASE, TERM
    2. NOT
    3. AND
    4. OR
    """
    
    def __init__(self):
        # Define operator precedence
        self.precedence = {
            'OR': 1,
            'AND': 2,
            'NOT': 3,
        }

    def build_ast(self, query: str) -> Union[QueryNode, str, None]:
        """
        Main public method. Parses a query string and returns the
        root QueryNode of the resulting AST.
        """
        try:
            tokens = tokenize_query(query)
            rpn_queue = self._shunting_yard(tokens)
            ast = self._build_ast_from_rpn(rpn_queue)
            return ast
        except (ValueError, IndexError) as e:
            print(f"Query parsing error: {e}")
            return None

    def _shunting_yard(self, tokens: List) -> Deque:
        """
        Implements the Shunting-yard algorithm to convert an
        infix token list to a postfix (RPN) queue.
        """
        output_queue: Deque = deque()
        operator_stack: Deque = deque()

        for token in tokens:
            if isinstance(token, tuple):  # TERM or PHRASE
                output_queue.append(token)
                
            elif token == '(':
                operator_stack.append(token)
                
            elif token == ')':
                while operator_stack and operator_stack[-1] != '(':
                    output_queue.append(operator_stack.pop())
                if not operator_stack:
                    raise ValueError("Mismatched parentheses (missing '(').")
                operator_stack.pop()  # Discard the '('
                
            elif token in self.precedence:  # AND, OR, NOT
                # Pop operators with higher or equal precedence
                while (operator_stack and 
                       operator_stack[-1] in self.precedence and
                       self.precedence[operator_stack[-1]] >= self.precedence[token]):
                    output_queue.append(operator_stack.pop())
                operator_stack.append(token)
                
            else:
                raise ValueError(f"Unknown token: {token}")

        # Pop remaining operators from the stack to the queue
        while operator_stack:
            op = operator_stack.pop()
            if op == '(':
                raise ValueError("Mismatched parentheses (missing ')').")
            output_queue.append(op)
            
        return output_queue

    def _build_ast_from_rpn(self, rpn_queue: Deque) -> Union[QueryNode, str, None]:
        """
        Builds an Abstract Syntax Tree (AST) from a postfix (RPN) queue.
        Corrected stack handling for operators.
        """
        if not rpn_queue:
            return None

        # Stack now holds QueryNode objects or raw term/phrase strings for leaf nodes
        stack: Deque[QueryNode] = deque()

        while rpn_queue:
            token = rpn_queue.popleft()

            if isinstance(token, tuple):  # ('TERM', 'apple') or ('PHRASE', 'big apple')
                op_type, value = token
                # Create leaf nodes directly
                stack.append(QueryNode(op_type, left=value))

            elif token in ('AND', 'OR'):  # Binary operators
                # Check stack size BEFORE popping
                if len(stack) < 2:
                    # Raise a more specific error
                    raise ValueError(f"Invalid query: Not enough operands for '{token}'.")
                # Important: RPN order means right operand is popped first
                right = stack.pop()
                left = stack.pop()
                stack.append(QueryNode(token, left, right)) # Push the new subtree

            elif token == 'NOT':  # Unary operator
                # Check stack size BEFORE popping
                if len(stack) < 1:
                    raise ValueError("Invalid query: Missing operand for 'NOT'.")
                left = stack.pop() # Operand for NOT
                # Push the new NOT subtree
                stack.append(QueryNode(token, left=left, right=None)) # NOT has no right child

            else:
                 # Should not happen if tokenizer and shunting yard are correct
                 raise ValueError(f"Unexpected token in RPN queue: {token}")


        # After processing all tokens, the stack should contain exactly one item: the root of the AST
        if len(stack) != 1:
                  # If fallback fails, raise error
                  raise ValueError(f"Invalid query expression resulted in {len(stack)} items on stack.")

        return stack.pop() # Return the single root node