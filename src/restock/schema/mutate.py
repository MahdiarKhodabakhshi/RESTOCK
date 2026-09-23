"""Simulated API changes.

Training needs many more schema versions than Saleor has released. A mutation
changes the schema the agent sees, while the server keeps running the real one:
queries written against the mutated schema are validated against it and then
rewritten back before they are executed.

The mutations are the kinds of change that real releases make: fields are
removed, renamed or added under a second name, whole types go away, input
fields and arguments change, an enum is replaced by a string.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from random import Random
from typing import Any

from graphql import (
    ArgumentNode,
    DefinitionNode,
    DocumentNode,
    EnumTypeDefinitionNode,
    EnumValueNode,
    FieldDefinitionNode,
    FieldNode,
    GraphQLError,
    GraphQLNamedType,
    GraphQLSchema,
    InlineFragmentNode,
    InputObjectTypeDefinitionNode,
    InputValueDefinitionNode,
    InterfaceTypeDefinitionNode,
    ListTypeNode,
    ListValueNode,
    NamedTypeNode,
    NameNode,
    NonNullTypeNode,
    ObjectFieldNode,
    ObjectTypeDefinitionNode,
    SelectionSetNode,
    StringValueNode,
    TypeInfo,
    TypeInfoVisitor,
    TypeNode,
    Undefined,
    UnionTypeDefinitionNode,
    ValueNode,
    Visitor,
    get_named_type,
    is_enum_type,
    is_input_object_type,
    is_interface_type,
    is_object_type,
    parse,
    print_ast,
    validate,
    visit,
)

from restock.schema.diff import reachable_types
from restock.schema.names import new_name

RENAME_STYLE = "suffix"
PAGINATION = frozenset({"first", "last", "after", "before"})
# The shape of a paged list is a convention of the API as a whole, not of one release.
CONNECTION_FIELDS = frozenset({"edges", "node", "cursor", "pageInfo"})


@dataclass(frozen=True)
class Rename:
    """A field of an object type gets a new name."""

    type_name: str
    field: str
    new_name: str


@dataclass(frozen=True)
class Remove:
    """A field of an object type goes away."""

    type_name: str
    field: str


@dataclass(frozen=True)
class Alias:
    """A field of an object type can also be asked for under a second name.

    This is the additive change most releases consist of. Nothing that worked
    stops working.
    """

    type_name: str
    field: str
    new_name: str


@dataclass(frozen=True)
class RemoveType:
    """An object type goes away, and with it every field that returned it."""

    type_name: str


@dataclass(frozen=True)
class RenameArgument:
    type_name: str
    field: str
    argument: str
    new_name: str


@dataclass(frozen=True)
class RemoveArgument:
    type_name: str
    field: str
    argument: str


@dataclass(frozen=True)
class RenameInputField:
    type_name: str
    field: str
    new_name: str


@dataclass(frozen=True)
class RemoveInputField:
    type_name: str
    field: str


@dataclass(frozen=True)
class RenameEnumValue:
    type_name: str
    value: str
    new_name: str


@dataclass(frozen=True)
class RemoveEnumValue:
    type_name: str
    value: str


@dataclass(frozen=True)
class EnumToString:
    """An enum is dropped and everything it typed takes a string instead.

    The values stay the same, but a query has to write ``"POPUP"`` where it
    wrote ``POPUP``.
    """

    type_name: str


Mutation = (
    Rename
    | Remove
    | Alias
    | RemoveType
    | RenameArgument
    | RemoveArgument
    | RenameInputField
    | RemoveInputField
    | RenameEnumValue
    | RemoveEnumValue
    | EnumToString
)


class InvalidQuery(ValueError):
    """The query does not validate against the schema it was written for."""

    def __init__(self, errors: Sequence[GraphQLError]):
        super().__init__("; ".join(error.message for error in errors))
        self.errors = list(errors)


# -- what can change ---------------------------------------------------------------------


@dataclass(frozen=True)
class Candidates:
    """The parts of the query side of a schema that a mutation can target."""

    fields: tuple[tuple[str, str], ...]
    """(object type, field), for renames, removals and aliases."""
    types: tuple[str, ...]
    """Object types that can be removed."""
    arguments: tuple[tuple[str, str, str], ...]
    """(object type, field, argument)."""
    inputs: tuple[tuple[str, str], ...]
    """(input type, field)."""
    enums: tuple[str, ...]
    """Enums that can be replaced by a string."""
    values: tuple[tuple[str, str], ...]
    """(enum, value) of enums that only ever go into a query, never come out of one."""


def mutable_fields(schema: GraphQLSchema) -> list[tuple[str, str]]:
    """Fields on the query side that can change without touching another type.

    Fields declared by an interface are left out, because changing them on one
    type would require the same change on every other implementation.
    """
    fields = []
    for name in sorted(reachable_types(schema, schema.query_type)):
        type_ = schema.type_map[name]
        if not is_object_type(type_) or name.startswith("__"):
            continue
        inherited = {field for interface in type_.interfaces for field in interface.fields}
        fields.extend((name, field) for field in type_.fields if field not in inherited)
    return fields


def candidates(schema: GraphQLSchema) -> Candidates:
    """Everything on the query side of ``schema`` that a mutation can target."""
    query_side = sorted(reachable_types(schema, schema.query_type))
    fields = [pair for pair in mutable_fields(schema) if pair[1] not in CONNECTION_FIELDS]
    owners = [schema.type_map[name] for name in query_side]
    composites = [type_ for type_ in owners if is_object_type(type_) or is_interface_type(type_)]

    arguments = [
        (type_name, field, argument)
        for type_name, field in fields
        for argument in schema.type_map[type_name].fields[field].args
        if argument not in PAGINATION
    ]
    inputs = [
        (type_.name, field)
        for type_ in owners
        if is_input_object_type(type_)
        for field in type_.fields
    ]

    output_enums = {
        get_named_type(field.type).name for type_ in composites for field in type_.fields.values()
    }
    defaults = _enums_with_defaults(schema)
    input_enums = {
        get_named_type(argument.type).name
        for type_ in composites
        for field in type_.fields.values()
        for argument in field.args.values()
    } | {
        get_named_type(field.type).name
        for type_ in owners
        if is_input_object_type(type_)
        for field in type_.fields.values()
    }
    enums = [name for name in query_side if is_enum_type(schema.type_map[name])]
    values = [
        (name, value)
        for name in enums
        if name in input_enums and name not in output_enums and name not in defaults
        for value in schema.type_map[name].values
    ]

    roots = {root.name for root in (schema.query_type, schema.mutation_type) if root}
    types = [
        type_.name
        for type_ in owners
        if is_object_type(type_)
        and type_.name not in roots
        and not type_.name.startswith("__")
        and not type_.fields.keys() & {"edges", "node"}
    ]
    return Candidates(
        fields=tuple(fields),
        types=tuple(types),
        arguments=tuple(arguments),
        inputs=tuple(inputs),
        enums=tuple(name for name in enums if name in input_enums),
        values=tuple(values),
    )


def _enums_with_defaults(schema: GraphQLSchema) -> set[str]:
    """Enums one of whose values is the default of an argument or input field."""
    found = set()
    for type_ in schema.type_map.values():
        if is_input_object_type(type_):
            inputs = list(type_.fields.values())
        elif is_object_type(type_) or is_interface_type(type_):
            inputs = [arg for field in type_.fields.values() for arg in field.args.values()]
        else:
            continue
        for item in inputs:
            named = get_named_type(item.type)
            if is_enum_type(named) and _has_default(item):
                found.add(named.name)
    return found


def _has_default(item: Any) -> bool:
    # graphql-core keeps a default from the SDL in `default`, one given in code in
    # `default_value`, and marks the absence of the latter with `Undefined`.
    return getattr(item, "default", None) is not None or item.default_value is not Undefined


def sample_mutations(
    schema: GraphQLSchema,
    rng: Random,
    *,
    renames: int = 0,
    removals: int = 0,
    among: Sequence[tuple[str, str]] | None = None,
    style: str = RENAME_STYLE,
) -> list[Mutation]:
    """Draw distinct fields to rename and remove, keeping every type non-empty.

    ``among`` limits the draw to the given (type, field) pairs, for changes
    that have to land on the fields of one query. It defaults to every field
    of ``mutable_fields``.
    """
    remaining = {name: len(getattr(t, "fields", ())) for name, t in schema.type_map.items()}
    pool = mutable_fields(schema) if among is None else list(among)
    rng.shuffle(pool)

    mutations: list[Mutation] = []
    for type_name, field in pool:
        if renames:
            taken = schema.type_map[type_name].fields
            mutations.append(Rename(type_name, field, new_name(field, style, rng, taken)))
            renames -= 1
        elif removals and remaining[type_name] > 1:
            mutations.append(Remove(type_name, field))
            remaining[type_name] -= 1
            removals -= 1
        if not renames and not removals:
            return mutations
    raise ValueError("schema has too few mutable fields for the requested mutations")


# -- the mutated schema ------------------------------------------------------------------


def apply_mutations(document: DocumentNode, mutations: Iterable[Mutation]) -> DocumentNode:
    """Return a copy of a schema document with the mutations applied."""
    plan = _Plan(mutations)
    definitions = [_mutate_definition(definition, plan) for definition in document.definitions]
    plan.raise_for_leftovers()
    definitions = [definition for definition in definitions if definition is not None]
    if plan.removed_types:
        definitions = _drop_types(definitions, set(plan.removed_types))
    return replace(document, definitions=tuple(definitions))


class _Plan:
    """The mutations of one version, indexed by what they change."""

    def __init__(self, mutations: Iterable[Mutation]):
        self.fields: dict[str, dict[str, list[Mutation]]] = {}
        self.arguments: dict[tuple[str, str], dict[str, Mutation]] = {}
        self.inputs: dict[str, dict[str, Mutation]] = {}
        self.values: dict[str, dict[str, Mutation]] = {}
        self.strings: set[str] = set()
        self.removed_types: list[str] = []
        self.seen_strings: set[str] = set()
        for mutation in mutations:
            if isinstance(mutation, Rename | Remove | Alias):
                by_field = self.fields.setdefault(mutation.type_name, {})
                by_field.setdefault(mutation.field, []).append(mutation)
            elif isinstance(mutation, RenameArgument | RemoveArgument):
                key = (mutation.type_name, mutation.field)
                self.arguments.setdefault(key, {})[mutation.argument] = mutation
            elif isinstance(mutation, RenameInputField | RemoveInputField):
                self.inputs.setdefault(mutation.type_name, {})[mutation.field] = mutation
            elif isinstance(mutation, RenameEnumValue | RemoveEnumValue):
                self.values.setdefault(mutation.type_name, {})[mutation.value] = mutation
            elif isinstance(mutation, EnumToString):
                self.strings.add(mutation.type_name)
            elif isinstance(mutation, RemoveType):
                self.removed_types.append(mutation.type_name)
            else:
                raise TypeError(f"not a mutation: {mutation!r}")
        self.seen_types: set[str] = set()

    def raise_for_leftovers(self) -> None:
        """Every mutation has to have found what it names."""
        missing = [f"{type_name}.{field}" for type_name, by in self.fields.items() for field in by]
        missing += [
            f"{type_name}.{field}({argument}:)"
            for (type_name, field), by in self.arguments.items()
            for argument in by
        ]
        missing += [f"{type_name}.{field}" for type_name, by in self.inputs.items() for field in by]
        missing += [f"{type_name}.{value}" for type_name, by in self.values.items() for value in by]
        missing += sorted(self.strings - self.seen_strings)
        missing += [name for name in self.removed_types if name not in self.seen_types]
        if missing:
            raise KeyError(f"nothing to change at: {', '.join(missing)}")


def _mutate_definition(definition: DefinitionNode, plan: _Plan) -> DefinitionNode | None:
    name = getattr(getattr(definition, "name", None), "value", None)
    if isinstance(definition, ObjectTypeDefinitionNode):
        plan.seen_types.add(name)
        field_changes = plan.fields.pop(name, {})
        fields: list[FieldDefinitionNode] = []
        for field in definition.fields:
            field_name = field.name.value
            field = _mutate_arguments(field, plan.arguments.pop((name, field_name), {}), plan)
            changes = field_changes.pop(field_name, [])
            if not any(isinstance(change, Remove) for change in changes):
                renamed = next((c.new_name for c in changes if isinstance(c, Rename)), field_name)
                fields.append(replace(field, name=NameNode(value=renamed)))
            fields.extend(
                replace(field, name=NameNode(value=change.new_name))
                for change in changes
                if isinstance(change, Alias)
            )
        if field_changes:
            plan.fields[name] = field_changes
        return replace(definition, fields=tuple(fields))
    if isinstance(definition, InterfaceTypeDefinitionNode):
        fields = tuple(_mutate_arguments(field, {}, plan) for field in definition.fields)
        return replace(definition, fields=fields)
    if isinstance(definition, InputObjectTypeDefinitionNode):
        changes = plan.inputs.pop(name, {})
        fields = []
        for field in definition.fields:
            change = changes.pop(field.name.value, None)
            if isinstance(change, RemoveInputField):
                continue
            if isinstance(change, RenameInputField):
                field = replace(field, name=NameNode(value=change.new_name))
            fields.append(_retype_input(field, plan))
        if changes:
            plan.inputs[name] = changes
        return replace(definition, fields=tuple(fields))
    if isinstance(definition, EnumTypeDefinitionNode):
        if name in plan.strings:
            plan.seen_strings.add(name)
            return None
        changes = plan.values.pop(name, {})
        values = []
        for value in definition.values:
            change = changes.pop(value.name.value, None)
            if isinstance(change, RemoveEnumValue):
                continue
            if isinstance(change, RenameEnumValue):
                value = replace(value, name=NameNode(value=change.new_name))
            values.append(value)
        if changes:
            plan.values[name] = changes
        return replace(definition, values=tuple(values))
    return definition


def _mutate_arguments(
    field: FieldDefinitionNode, changes: dict[str, Mutation], plan: _Plan
) -> FieldDefinitionNode:
    changes = dict(changes)
    arguments = []
    for argument in field.arguments or ():
        change = changes.pop(argument.name.value, None)
        if isinstance(change, RemoveArgument):
            continue
        if isinstance(change, RenameArgument):
            argument = replace(argument, name=NameNode(value=change.new_name))
        arguments.append(_retype_input(argument, plan))
    if changes:
        missing = ", ".join(changes)
        raise KeyError(f"nothing to change at: {field.name.value}({missing}:)")
    return replace(field, arguments=tuple(arguments), type=_retype(field.type, plan.strings))


def _retype_input(node: InputValueDefinitionNode, plan: _Plan) -> InputValueDefinitionNode:
    """Turn an argument or input field of a dropped enum into one that takes a string."""
    if _named(node.type) not in plan.strings:
        return node
    default = node.default_value
    return replace(
        node,
        type=_retype(node.type, plan.strings),
        default_value=_to_string(default) if default is not None else None,
    )


def _retype(node: TypeNode, strings: set[str]) -> TypeNode:
    if isinstance(node, ListTypeNode | NonNullTypeNode):
        return replace(node, type=_retype(node.type, strings))
    if node.name.value in strings:
        return NamedTypeNode(name=NameNode(value="String"))
    return node


def _named(node: TypeNode) -> str:
    while isinstance(node, ListTypeNode | NonNullTypeNode):
        node = node.type
    return node.name.value


def _drop_types(definitions: list[DefinitionNode], removed: set[str]) -> list[DefinitionNode]:
    """Remove types and whatever cannot exist without them.

    A field that returned a removed type goes. A type that is left without
    fields goes too, and so does the edge or connection that wrapped a removed
    type, since a list of nothing is not something a server would keep.
    """
    changed = True
    while changed:
        changed = False
        kept: list[DefinitionNode] = []
        for definition in definitions:
            name = getattr(getattr(definition, "name", None), "value", None)
            if name in removed:
                changed = True
                continue
            if isinstance(definition, ObjectTypeDefinitionNode | InterfaceTypeDefinitionNode):
                fields = tuple(f for f in definition.fields if _named(f.type) not in removed)
                lost = {f.name.value for f in definition.fields} - {f.name.value for f in fields}
                if not fields or lost & {"node", "edges"}:
                    removed.add(name)
                    changed = True
                    continue
                interfaces = tuple(
                    i for i in definition.interfaces or () if i.name.value not in removed
                )
                definition = replace(definition, fields=fields, interfaces=interfaces)
            elif isinstance(definition, UnionTypeDefinitionNode):
                members = tuple(t for t in definition.types if t.name.value not in removed)
                if not members:
                    removed.add(name)
                    changed = True
                    continue
                definition = replace(definition, types=members)
            kept.append(definition)
        definitions = kept
    return definitions


# -- queries between the two schemas -----------------------------------------------------


def rewrite_query(
    query: str,
    mutated: GraphQLSchema,
    mutations: Iterable[Mutation],
    real: GraphQLSchema | None = None,
) -> str:
    """Translate a query written against the mutated schema into one for the real schema.

    Renamed fields get their original name back and an alias, so the response
    has the keys the query asked for. ``real`` is needed when an enum was
    replaced by a string, to know where a string has to become an enum value
    again.

    Raises:
        InvalidQuery: the query is not valid on the mutated schema, for example
            because it selects a removed field or uses a pre-rename name.
    """
    document = parse(query)
    errors = validate(mutated, document)
    if errors:
        raise InvalidQuery(errors)
    names = _Names(mutations, real, to_real=True)
    return print_ast(_translate(document, mutated, names))


def rename_query_fields(query: str, real: GraphQLSchema, mutations: Iterable[Mutation]) -> str:
    """Rewrite a query on ``real`` so that it uses the names of the mutated schema.

    Fields, arguments, input fields and enum values get their new names, and a
    value of an enum that became a string is written as a string. What the
    mutated schema removed is left as it is: the result is then not valid on
    that schema, which is how a caller finds out.
    """
    mutations = list(mutations)
    if not mutations:
        return query
    document = parse(query)
    errors = validate(real, document)
    if errors:
        raise InvalidQuery(errors)
    names = _Names(mutations, real, to_real=False)
    return print_ast(_translate(document, real, names))


class _Names:
    """Lookup tables for one direction of translation."""

    def __init__(self, mutations: Iterable[Mutation], real: GraphQLSchema | None, *, to_real: bool):
        self.to_real = to_real
        self.fields: dict[tuple[str, str], str] = {}
        self.arguments: dict[tuple[str, str, str], str] = {}
        self.inputs: dict[tuple[str, str], str] = {}
        self.values: dict[tuple[str, str], str] = {}
        self.real_fields: dict[tuple[str, str], str] = {}
        strings = set()
        for mutation in mutations:
            if isinstance(mutation, Rename | Alias):
                self.real_fields[(mutation.type_name, mutation.new_name)] = mutation.field
                if to_real:
                    self.fields[(mutation.type_name, mutation.new_name)] = mutation.field
                elif isinstance(mutation, Rename):
                    self.fields[(mutation.type_name, mutation.field)] = mutation.new_name
            elif isinstance(mutation, RenameArgument):
                old = (mutation.type_name, mutation.field, mutation.argument)
                new = (mutation.type_name, mutation.field, mutation.new_name)
                self.arguments[new if to_real else old] = (
                    mutation.argument if to_real else mutation.new_name
                )
            elif isinstance(mutation, RenameInputField):
                key = mutation.new_name if to_real else mutation.field
                self.inputs[(mutation.type_name, key)] = (
                    mutation.field if to_real else mutation.new_name
                )
            elif isinstance(mutation, RenameEnumValue):
                key = mutation.new_name if to_real else mutation.value
                self.values[(mutation.type_name, key)] = (
                    mutation.value if to_real else mutation.new_name
                )
            elif isinstance(mutation, EnumToString):
                strings.add(mutation.type_name)
        self.string_arguments: set[tuple[str, str, str]] = set()
        self.string_inputs: set[tuple[str, str]] = set()
        if strings:
            if real is None:
                raise ValueError("the real schema is needed to undo an enum that became a string")
            self._find_strings(real, strings)

    def _find_strings(self, real: GraphQLSchema, strings: set[str]) -> None:
        """Note every argument and input field, by its real names, that a dropped enum typed."""
        for type_ in real.type_map.values():
            if is_object_type(type_) or is_interface_type(type_):
                for field_name, field in type_.fields.items():
                    for argument_name, argument in field.args.items():
                        if get_named_type(argument.type).name in strings:
                            self.string_arguments.add((type_.name, field_name, argument_name))
            elif is_input_object_type(type_):
                for field_name, field in type_.fields.items():
                    if get_named_type(field.type).name in strings:
                        self.string_inputs.add((type_.name, field_name))

    def convert(self, value: ValueNode) -> ValueNode:
        """Write a value the way the target schema takes it at a string-for-enum place."""
        return _to_enum(value) if self.to_real else _to_string(value)


def _translate(document: DocumentNode, schema: GraphQLSchema, names: _Names) -> DocumentNode:
    """Rename what a query names, walking it with the types of the schema it is valid on."""
    type_info = TypeInfo(schema)

    class Translate(Visitor):
        # Everything is changed on leave, so that whatever lies inside a node is
        # still resolved against the schema the query was written for.
        def leave_enum_value(self, node: EnumValueNode, *_):
            enum = type_info.get_input_type()
            enum = get_named_type(enum) if enum is not None else None
            new = names.values.get((enum.name, node.value)) if enum is not None else None
            return replace(node, value=new) if new is not None else None

        def leave_object_field(self, node: ObjectFieldNode, *_):
            parent = type_info.get_parent_input_type()
            if parent is None:
                return None
            parent = get_named_type(parent)
            name = node.name.value
            other = names.inputs.get((parent.name, name), name)
            real_name = other if names.to_real else name
            value = node.value
            if (parent.name, real_name) in names.string_inputs:
                value = names.convert(value)
            if other == name and value is node.value:
                return None
            return replace(node, name=NameNode(value=other), value=value)

        def leave_argument(self, node: ArgumentNode, _key, _parent, _path, ancestors):
            parent = type_info.get_parent_type()
            owner = ancestors[-1]
            if parent is None or not isinstance(owner, FieldNode):
                return None
            field = owner.name.value
            real_field = (
                names.real_fields.get((parent.name, field), field) if names.to_real else field
            )
            name = node.name.value
            other = names.arguments.get((parent.name, real_field, name), name)
            real_name = other if names.to_real else name
            value = node.value
            if (parent.name, real_field, real_name) in names.string_arguments:
                value = names.convert(value)
            if other == name and value is node.value:
                return None
            return replace(node, name=NameNode(value=other), value=value)

        def leave_field(self, node: FieldNode, *_):
            parent = type_info.get_parent_type()
            other = names.fields.get((parent.name, node.name.value)) if parent else None
            if other is None:
                return None
            if names.to_real:
                # The response keeps the key the query asked for.
                return replace(node, name=NameNode(value=other), alias=node.alias or node.name)
            return replace(node, name=NameNode(value=other))

    return visit(document, TypeInfoVisitor(type_info, Translate()))


def _to_string(value: ValueNode) -> ValueNode:
    if isinstance(value, EnumValueNode):
        return StringValueNode(value=value.value)
    if isinstance(value, ListValueNode):
        return replace(value, values=tuple(_to_string(item) for item in value.values))
    return value


def _to_enum(value: ValueNode) -> ValueNode:
    if isinstance(value, StringValueNode):
        return EnumValueNode(value=value.value)
    if isinstance(value, ListValueNode):
        return replace(value, values=tuple(_to_enum(item) for item in value.values))
    return value


# -- responses ---------------------------------------------------------------------------


def rename_response_keys(
    data: Any, query: str, real: GraphQLSchema, mutations: Iterable[Mutation]
) -> Any:
    """The response to ``query`` as a server with the renames applied would key it.

    ``data`` is what the real server returned for ``query``. A field that was
    selected without an alias answers under its name, so on the mutated version
    it answers under its new name. Values are not touched.
    """
    renames = {
        (mutation.type_name, mutation.field): mutation.new_name
        for mutation in mutations
        if isinstance(mutation, Rename)
    }
    if not renames:
        return data
    operation = parse(query).definitions[0]
    return _rename_keys(data, operation.selection_set, real.query_type, real, renames)


def _rename_keys(
    data: Any,
    selection_set: SelectionSetNode | None,
    parent: GraphQLNamedType | None,
    schema: GraphQLSchema,
    renames: dict[tuple[str, str], str],
) -> Any:
    if isinstance(data, list):
        return [_rename_keys(item, selection_set, parent, schema, renames) for item in data]
    if not isinstance(data, dict) or selection_set is None or parent is None:
        return data

    renamed = dict(data)
    for selection in selection_set.selections:
        if isinstance(selection, InlineFragmentNode):
            condition = selection.type_condition
            inner = schema.type_map.get(condition.name.value) if condition else parent
            renamed = _rename_keys(renamed, selection.selection_set, inner, schema, renames)
        elif isinstance(selection, FieldNode):
            name = selection.name.value
            key = selection.alias.value if selection.alias else name
            if key not in renamed:
                continue
            definition = getattr(parent, "fields", {}).get(name)
            inner = get_named_type(definition.type) if definition else None
            value = _rename_keys(renamed.pop(key), selection.selection_set, inner, schema, renames)
            new_key = key if selection.alias else renames.get((parent.name, name), name)
            renamed[new_key] = value
    return renamed
