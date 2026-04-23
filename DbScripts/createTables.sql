CREATE TABLE IF NOT EXISTS Author(
  authorId INT NOT NULL AUTO_INCREMENT,
  name VARCHAR(255) NOT NULL,
  CreatedDate TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY(AuthorId),
  INDEX (name)
);

CREATE TABLE IF NOT EXISTS Book(
	bookId INT NOT NULL AUTO_INCREMENT,
	title VARCHAR(255) NOT NULL,
	createdDate TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY(bookId),
    INDEX (title)
);

CREATE TABLE IF NOT EXISTS AuthorBookLink(
	AuthorBookLinkId INT NOT NULL AUTO_INCREMENT,
	authorId INT NOT NULL,
	bookId INT NOT NULL,
    PRIMARY KEY(AuthorBookLinkId),
    INDEX (authorId),
    INDEX (bookId)
);

CREATE TABLE IF NOT EXISTS Token(
	tokenId INT NOT NULL AUTO_INCREMENT,
    wordOrder INT NOT NULL,
	vocabId INT NOT NULL,
	morphemeId INT NOT NULL,
	bookId INT NOT NULL,
	createdDate TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY(tokenId),
    INDEX (bookId),
    INDEX (vocabId),
    foreign key (bookId) REFERENCES Book(bookId),
	foreign key (morphemeId) REFERENCES Morpheme(MorphemeId),
    foreign key (vocabId) REFERENCES Vocabulary(vocabularyId)
);

CREATE TABLE IF NOT EXISTS Morpheme(
	MorphemeId INT NOT NULL unique,
	value VARCHAR(2) NOT NULL unique,
	PRIMARY KEY(MorphemeId),
    INDEX (value)
);


CREATE TABLE IF NOT EXISTS Vocabulary(
	vocabularyId INT NOT NULL unique,
	value VARCHAR(255) NOT NULL unique,
	PRIMARY KEY(vocabularyId),
    INDEX (value)
);

Create TABLE IF NOT EXISTS VocabBookFrequency(
	frequencyId INT NOT NULL AUTO_INCREMENT,
    vocabId INT NOT NULL,
    bookId INT NOT NULL,
    count INT default 0, 
	PRIMARY KEY(frequencyId),
    INDEX (bookId),
    INDEX (vocabId),
    foreign key (bookId) REFERENCES Book(bookId),
    foreign key (vocabId) REFERENCES Vocabulary(vocabularyId)
);


