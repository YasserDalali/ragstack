"""Change the access grants on a document that is already ingested."""

from __future__ import annotations

import typer

from ragstack.domain.models import AccessGrant, PrincipalType

from ._common import run

app = typer.Typer(help="Change the access grants on an existing document.", no_args_is_help=True)


def _grants(document_id: str, user: list[str], group: list[str], everyone: bool) -> list[AccessGrant]:
    if not (user or group or everyone):
        raise typer.BadParameter("pass at least one of --user, --group, --everyone")
    grants = [
        AccessGrant(document_id=document_id, principal_type=PrincipalType.USER, principal_id=u) for u in user
    ]
    grants += [
        AccessGrant(document_id=document_id, principal_type=PrincipalType.GROUP, principal_id=g)
        for g in group
    ]
    if everyone:
        grants.append(AccessGrant(document_id=document_id, principal_type=PrincipalType.EVERYONE))
    return grants


def _name(grant: AccessGrant) -> str:
    if grant.principal_type is PrincipalType.EVERYONE:
        return "everyone"
    return f"{grant.principal_type.value} {grant.principal_id}"


@app.command()
def grant(
    document_id: str,
    user: list[str] = typer.Option([], help="grant to these user ids"),
    group: list[str] = typer.Option([], help="grant to these group ids"),
    everyone: bool = typer.Option(False, help="grant to the whole tenant"),
    tenant: str = typer.Option("default"),
) -> None:
    """Add a grant on an existing document."""

    grants = _grants(document_id, user, group, everyone)

    async def go(c):  # type: ignore[no-untyped-def]
        doc = await c.documents.get(tenant, document_id)
        if doc is None or doc.is_deleted:
            typer.echo(f"✗ no document {document_id} in tenant {tenant}", err=True)
            raise typer.Exit(1)
        for g in grants:
            await c.access.grant(g)
            typer.echo(f"✓ granted {_name(g)} on {document_id}")

    run(go)


@app.command()
def revoke(
    document_id: str,
    user: list[str] = typer.Option([], help="revoke from these user ids"),
    group: list[str] = typer.Option([], help="revoke from these group ids"),
    everyone: bool = typer.Option(False, help="revoke from the whole tenant"),
    tenant: str = typer.Option("default"),
) -> None:
    """Remove a grant on an existing document."""

    grants = _grants(document_id, user, group, everyone)

    async def go(c):  # type: ignore[no-untyped-def]
        doc = await c.documents.get(tenant, document_id)
        if doc is None or doc.is_deleted:
            typer.echo(f"✗ no document {document_id} in tenant {tenant}", err=True)
            raise typer.Exit(1)
        for g in grants:
            if await c.access.revoke(g):
                typer.echo(f"✓ revoked {_name(g)} on {document_id}")
            else:
                typer.echo(f"· {_name(g)} had no grant on {document_id}")

    run(go)


@app.command("list")
def list_grants(document_id: str, tenant: str = typer.Option("default")) -> None:
    """Show the grants on a document."""

    async def go(c):  # type: ignore[no-untyped-def]
        doc = await c.documents.get(tenant, document_id)
        if doc is None or doc.is_deleted:
            typer.echo(f"✗ no document {document_id} in tenant {tenant}", err=True)
            raise typer.Exit(1)
        typer.echo(f"{doc.source_name} ({doc.id})")
        for g in await c.access.grants_for(document_id):
            typer.echo(f"  {_name(g)}")

    run(go)
