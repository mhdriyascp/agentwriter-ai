from app import main


def test_main(capsys):
    main()
    assert "Environment:" in capsys.readouterr().out
