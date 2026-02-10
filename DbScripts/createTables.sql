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
	authorId INT NOT NULL,
	bookId INT NOT NULL,
    PRIMARY KEY(bookId),
    INDEX (authorId)
);

CREATE TABLE IF NOT EXISTS Token(
	tokenId INT NOT NULL AUTO_INCREMENT,
	tokVal VARCHAR(255) NOT NULL,
	morphemeId INT NOT NULL,
	bookId INT NOT NULL,
	createdDate TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY(tokenId),
    INDEX (tokVal),
    INDEX (bookId),
    INDEX (morphemeId),
    foreign key (bookId) REFERENCES Book(bookId),
	foreign key (morphemeId) REFERENCES Morpheme(MorphemeId)
);

CREATE TABLE IF NOT EXISTS Morpheme(
	MorphemeId INT NOT NULL unique,
	value VARCHAR(2) NOT NULL unique,
	PRIMARY KEY(MorphemeId),
    INDEX (value)
);

/* not implemented 
CREATE TABLE IF NOT EXISTS Vocabulary(
	vocabularyId INT NOT NULL unique,
	value VARCHAR(255) NOT NULL unique,
	PRIMARY KEY(vocabularyId),
    INDEX (value)
);
*/

