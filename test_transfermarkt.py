"""Transfermarkt sakat/cezalı ayrıştırıcı ve eşleştirici birim testleri."""

from __future__ import annotations

from goal_2_3_agent import transfermarkt as tm

SAMPLE_BAYERN_HTML = """
<html><body>
<div class="box">
  <h2>Suspensions and injuries</h2>
  <table class="items"><tbody>
    <tr><td colspan="6">Injuries</td></tr>
    <tr>
      <td>
        <table class="inline-table">
          <tr><td class="hauptlink"><a href="/harry-kane/profil/spieler/132098">Harry Kane</a></td></tr>
          <tr><td>Centre-Forward</td></tr>
        </table>
      </td>
      <td>33</td>
      <td>Syndesmotic ligament tear</td>
      <td>21/11/2026</td>
      <td></td>
      <td>4</td>
    </tr>
    <tr><td colspan="6">Suspensions</td></tr>
    <tr>
      <td>
        <table class="inline-table">
          <tr><td class="hauptlink"><a href="/joshua-kimmich/profil/spieler/161056">Joshua Kimmich</a></td></tr>
          <tr><td>Defensive Midfield</td></tr>
        </table>
      </td>
      <td>31</td>
      <td>Red card suspension</td>
      <td>29/11/2026</td>
      <td>19/12/2026</td>
      <td>3</td>
    </tr>
  </tbody></table>
</div>
<div class="box">
  <h2>Risk of suspension</h2>
  <table class="items"><tbody>
    <tr>
      <td>
        <table class="inline-table">
          <tr><td class="hauptlink"><a href="/dayot/profil/spieler/1">Dayot Upamecano</a></td></tr>
          <tr><td>Centre-Back</td></tr>
        </table>
      </td>
      <td>28</td>
      <td>4 yellow cards</td>
      <td></td><td></td><td></td>
    </tr>
  </tbody></table>
</div>
</body></html>
"""


def test_parse_absences_html_extracts_injuries_and_suspensions_only() -> None:
    rows = tm.parse_absences_html(SAMPLE_BAYERN_HTML)
    assert len(rows) == 2
    by_name = {r["player"]: r for r in rows}
    assert "Harry Kane" in by_name
    assert by_name["Harry Kane"]["category"] == "Injury"
    assert by_name["Harry Kane"]["position"] == "Centre-Forward"
    assert "Joshua Kimmich" in by_name
    assert by_name["Joshua Kimmich"]["category"] == "Suspension"
    assert by_name["Joshua Kimmich"]["position"] == "Defensive Midfield"
    # Kart sınırındaki oyuncu kesinlikle eksik sayılmamalı
    assert "Dayot Upamecano" not in by_name


def test_match_club_in_directory_aliases_and_no_city_united_collision() -> None:
    clubs = [
        {"name": "FC Bayern Munich", "slug": "fc-bayern-munchen", "verein_id": "27"},
        {"name": "SC Paderborn 07", "slug": "sc-paderborn-07", "verein_id": "127"},
        {"name": "Manchester United", "slug": "manchester-united", "verein_id": "985"},
        {"name": "Manchester City", "slug": "manchester-city", "verein_id": "281"},
        {"name": "Gaziantep FK", "slug": "gaziantep-fk", "verein_id": "2832"},
        {"name": "AZ Alkmaar", "slug": "az-alkmaar", "verein_id": "1090"},
    ]
    assert tm._match_club_in_directory("Bayern München", clubs)["verein_id"] == "27"
    assert tm._match_club_in_directory("SC Paderborn 07", clubs)["verein_id"] == "127"
    assert tm._match_club_in_directory("Man. United", clubs)["verein_id"] == "985"
    assert tm._match_club_in_directory("Man. City", clubs)["verein_id"] == "281"
    # 2 harfli kısa adlar ilgisiz kulüplerin alt dizesiyle yanlış eşleşmemeli
    assert tm._match_club_in_directory("AZ", [{"name": "Gaziantep FK", "slug": "gaziantep-fk", "verein_id": "2832"}]) is None
    assert tm._match_club_in_directory("AZ", clubs)["verein_id"] == "1090"


def test_network_error_propagates_as_error_not_not_found() -> None:
    tm.clear_transfermarkt_cache()
    orig_fetch = tm._tm_fetch_html
    try:
        tm._tm_fetch_html = lambda _path: (None, "Transfermarkt bağlantı hatası: offline")
        res = tm.get_team_absences_transfermarkt("Bayern München", league_id=78)
        assert res["status"] == "error"
        assert "offline" in (res.get("error") or "")
    finally:
        tm._tm_fetch_html = orig_fetch
        tm.clear_transfermarkt_cache()


if __name__ == "__main__":
    test_parse_absences_html_extracts_injuries_and_suspensions_only()
    test_match_club_in_directory_aliases_and_no_city_united_collision()
    test_network_error_propagates_as_error_not_not_found()
    print("Tüm Transfermarkt ayrıştırma ve eşleştirme testleri başarıyla geçti!")
