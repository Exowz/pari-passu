{
  description = "Pari Passu: development shell";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { nixpkgs, ... }:
    let
      systems = [
        "aarch64-darwin"
        "x86_64-linux"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          # Python itself is managed by uv from .python-version
          packages = with pkgs; [
            nodejs_26
            uv
            just
            git
            lefthook
            gitleaks
          ];
          shellHook = ''
            lefthook install >/dev/null 2>&1 || true
          '';
        };
      });
    };
}
